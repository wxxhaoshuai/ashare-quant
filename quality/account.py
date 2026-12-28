"""Long-only event replay with separate fresh-cash two-year trials and a continuous ledger."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from statistics import fmean, median

import numpy as np

from growth.goals import calendar_trials, track
from growth.risk import one_book
from ledger import Ledger, Order, charges, fen, price_limits, tradable_qty
from quality import ARMS, plan
from reconcile import checked, verify
from universe import identifier

GOAL = {"months": 24, "multiple": 2, "max_drawdown": 0.25}
FEES = ("commission", "stamp", "transfer", "impact")
REASONS = {
    "filled": "已买入",
    "existing": "已有持仓或当日重复",
    "slots": "预留名额已满",
    "below_lot": "预算不足一手",
    "cash_reserve": "预留资金不足",
    "cash": "可用现金不足",
    "suspended": "停牌",
    "limit_up": "开盘涨停",
    "limit_down": "开盘跌停",
    "risk_warning": "风险警示",
    "special_price_rule": "价格规则异常",
    "liquidity": "流动性上限",
    "buy_limit": "超过预留价",
    "unavailable_shares": "可卖股数不足",
    "invalid_lot": "零股限制",
}


@dataclass(frozen=True)
class Signal:
    key: str
    day: str
    code: str
    score: Fraction


def schedule(m, rows, arm):
    orders = defaultdict(list)
    for r in rows:
        if arm in r["arms"]:
            # A ten percent buffer floored at ten million implies a 100 million
            # denominator floor. Never divide by a negative or very small forecast.
            score = Fraction(
                r["low"] - r["expected"], max(10_000_000_000, abs(r["expected"]))
            )
            item = Signal(r["key"], r["date"], identifier(r["code"]), score)
            t = bisect_right(m.days, item.day)
            checked(m.begin <= t < len(m.days), "入场不在账户区间内")
            orders[t].append(item)
    return {
        t: sorted(batch, key=lambda x: (-x.score, x.code, x.key))
        for t, batch in orders.items()
    }


def capacity(m, t, code):
    p = m.panel
    j = p.j[code]
    adv = float(p.adv[t - 1, j])
    checked(
        np.isfinite(adv) and adv >= 0 and (p.c[t - 20 : t, j] > 0).all(),
        f"缺少历史成交额 {code} {m.days[t]}",
    )
    return fen(adv * m.cfg["max_order_adv"])


def instructions(m, rules, t, equity, ledger, held, batch, tickets):
    p, day = m.panel, m.days[t]
    planned = []
    for code, x in sorted(held.items()):
        if t >= x["due"]:
            planned.append(
                (
                    Order(
                        m.days[t - 1],
                        day,
                        code,
                        -ledger.holdings[code],
                        capacity(m, t, code),
                    ),
                    x,
                )
            )
    cash, busy = ledger.cash, set(held)
    target = equity * rules["position_bps"] // 10000
    for event in batch:
        c = event.code
        checked(
            event.key not in tickets and m.days[t - 1] <= event.day < day,
            "重复或错日委托",
        )
        px = p.close(t - 1, c)
        checked(px > 0, "前收缺失 " + c + day)
        n = tradable_qty(c, target // px)
        ticket = {
            "key": event.key,
            "code": c,
            "notice": event.day,
            "entry": day,
            "reference": px,
            "target": target,
            "qty": n,
            "reserve": 0,
            "reason": None,
            "due": t + rules["hold"],
            "buy_fen": 0,
            "sale_fen": 0,
            "fees": 0,
            "distribution": 0,
            "bonus": 0,
            "exit": None,
            "days": None,
            "pnl_fen": None,
            "sell_rejects": 0,
            "marked_fen": 0,
        }
        tickets[event.key] = ticket
        if c in busy:
            ticket["reason"] = "existing"
        elif len(busy) >= rules["slots"]:
            ticket["reason"] = "slots"
        elif not n:
            ticket["reason"] = "below_lot"
        else:
            ceiling = price_limits(c, day, px, False)[1]
            reserve = (
                ceiling * n
                + charges(day, ceiling * n, False, m.cfg, ledger.scale).total
            )
            if reserve > cash:
                ticket["reason"] = "cash_reserve"
            else:
                ticket["reserve"] = reserve
                cash -= reserve
                busy.add(c)
                planned.append(
                    (
                        Order(event.day, day, c, n, capacity(m, t, c), ceiling=ceiling),
                        ticket,
                    )
                )
    return planned


def match(m, t, book, held, planned, rules):
    day = m.days[t]
    change = m.conversions.get(day)
    if change:
        checked(
            change["old"] not in held
            and all(o.code != change["old"] for o, _ in planned),
            "持仓遇换股，暂停并单独核对",
        )
    seen = len(book.flows)
    book.begin(day, m.actions.get(day, ()))
    for f in book.flows[seen:]:
        x = held[f["code"]]
        x["distribution"] += f["gross"] - f["reserve"]
        x["bonus"] += f["delta"]
        f["key"] = x["key"]
    for order, x in planned:
        c = order.code
        tx = book.trade(order, m.panel.bars(t, c))
        tx["key"] = x["key"]
        q = tx["filled"]
        fees = sum(tx[k] for k in FEES)
        x["fees"] += fees
        if order.quantity > 0:
            x["reason"] = tx["reason"]
            if q:
                x["buy_fen"] = q * tx["price"]
                checked(
                    x["buy_fen"] + fees <= x["reserve"] and c not in held,
                    "超预留金额或重复持仓",
                )
                held[c] = x
        elif q:
            x["sale_fen"] += -q * tx["price"]
            if c not in book.holdings:
                x["exit"] = day
                x["days"] = t - x["due"] + rules["hold"]
                checked(x["days"] >= rules["hold"], "提前卖出")
                del held[c]
        else:
            x["sell_rejects"] += 1
    checked(
        book.holdings.keys() == held.keys() and len(held) <= rules["slots"],
        "持仓与目标不符",
    )
    return book.close({c: m.panel.close(t, c) for c in held})


def audit(m, book, tickets, held):
    p = m.panel
    check = verify(
        book.nav,
        book.orders,
        book.flows,
        book.positions,
        m.cfg,
        book.scale,
        price_check=lambda d, c: p.close(p.t[d], c),
        opening_check=lambda d, c: p.bars(p.t[d], c).opening,
    )
    for code, x in held.items():
        x["marked_fen"] = book.holdings[code] * p.close(p.t[book.day], code)
    for x in tickets.values():
        checked(
            x["reason"] in REASONS and (x["reason"] == "filled") == bool(x["buy_fen"]),
            "委托缺失",
        )
        if x["buy_fen"]:
            x["pnl_fen"] = (
                x["sale_fen"]
                + x["distribution"]
                + x["marked_fen"]
                - x["buy_fen"]
                - x["fees"]
            )
    checked(
        sum(x["pnl_fen"] or 0 for x in tickets.values())
        == check["final_equity_fen"] - fen(m.cfg["capital_cny"]),
        "逐笔损益与账户不符",
    )
    checked(
        sum(x["fees"] for x in tickets.values())
        == sum(sum(t[k] for k in FEES) for t in book.orders),
        "逐笔费用不符",
    )
    return check


def replay(m, rules, trial, signals, scale, *, assess_risk=False):
    first = m.panel.t[trial.first]
    last = m.panel.t[trial.last]
    book = Ledger(m.cfg, scale, prefunded=True)
    book.day = trial.anchor
    checked(m.days[first - 1] == book.day, "重启日历异常")
    held, tickets = {}, {}
    equity = book.cash
    for t in range(first, last + 1):
        planned = instructions(
            m, rules, t, equity, book, held, signals.get(t, ()), tickets
        )
        equity = match(m, t, book, held, planned, rules)
    check = audit(m, book, tickets, held)
    checked(
        len(tickets) == sum(len(b) for t, b in signals.items() if first <= t <= last),
        "存在未处理信号",
    )
    amounts = [fen(m.cfg["capital_cny"]), *[z["equity"] for z in book.nav]]
    dates = m.days[first - 1 : last + 1]
    score = track(dates, amounts, GOAL, full=trial.key == "full")
    filled = [x for x in tickets.values() if x["buy_fen"]]
    closed = [x for x in filled if x["exit"]]
    stats = dict(
        **asdict(trial),
        eligible=len(tickets),
        filled=len(filled),
        closed=len(closed),
        active=bool(filled),
        **score,
    )
    if assess_risk:
        stats["risk"] = None
        stats["open_dd"] = stats["upper_dd"] = None
        if filled:
            totals = sum(x["fees"] for x in tickets.values())
            marks = one_book(
                m,
                {"goal": GOAL},
                {**stats, "cost_fen": totals},
                {"nav": book.nav, "orders": book.orders, "holdings": book.positions},
            )
            stats.update(risk=marks, open_dd=marks["drawdown"], upper_dd=marks["upper"])
    if trial.key != "full":
        return stats
    total_fees = {k: sum(z[k] for z in book.orders) for k in FEES}
    invested = [z["market"] / z["equity"] for z in book.nav]
    # An explicit heuristic, not a tradeable account. Weight is yesterday's realized exposure.
    benchmark = m.index[first - 1 : last + 1]
    changes = np.diff(benchmark) / benchmark[:-1]
    weights = np.array([0.0, *invested[:-1]])
    approx = np.cumprod(np.r_[1.0, 1 + weights * changes])
    level = benchmark / benchmark[0]
    years = (np.datetime64(dates[-1]) - np.datetime64(dates[0])).astype(int) / 365.2425
    for x in tickets.values():
        due = x.pop("due")
        x["planned_exit"] = m.days[due] if due < len(m.days) else None
    stats.update(
        fees=total_fees,
        fees_fen=sum(total_fees.values()),
        skipped=dict(
            Counter(x["reason"] for x in tickets.values() if not x["buy_fen"])
        ),
        sell_rejects=dict(
            Counter(
                x["reason"]
                for x in book.orders
                if x["requested"] < 0 and not x["filled"]
            )
        ),
        win=sum(x["pnl_fen"] > 0 for x in closed) / len(closed) if closed else None,
        winners=sum(x["pnl_fen"] > 0 for x in closed),
        distribution_fen=sum(x["distribution"] for x in filled),
        exposure=fmean(invested),
        days_in=sum(v > 0 for v in invested),
        same_exposure=float(approx[-1] - 1),
        same_cagr=float(approx[-1] ** (1 / years) - 1),
        benchmark=float(level[-1] - 1),
        benchmark_cagr=float(level[-1] ** (1 / years) - 1),
        audit=check,
    )
    for i, nav in enumerate(book.nav, 1):
        nav.update(
            baseline=round(float(level[i]), 10), matched=round(float(approx[i]), 10)
        )
    return {
        "summary": stats,
        "nav": book.nav,
        "orders": book.orders,
        "flows": book.flows,
        "positions": book.positions,
        "trades": list(tickets.values()),
    }


def trials(m, rules):
    # Do not count December 2026 as a complete month.
    last = m.days[m.begin - 1 : -1]
    completed = max(d for d in last if d[:7] < m.days[-1][:7])
    full, _ = calendar_trials(
        m.days, {"first": rules["start"], "last": rules["end"], "goal": GOAL}
    )
    _, starts = calendar_trials(
        m.days, {"first": rules["start"], "last": completed, "goal": GOAL}
    )
    return full, starts


def runs(m, source):
    rules = plan()
    full, starts = trials(m, rules)
    for scope, rows in source.items():
        for arm in ARMS:
            signals = schedule(m, rows, arm)
            for scale in (1, 2):
                run = replay(m, rules, full, signals, scale, assess_risk=True)
                restarts = [
                    replay(m, rules, t, signals, scale, assess_risk=True)
                    for t in starts
                ]
                stats = run["summary"]
                totals = [r["total"] for r in restarts if r["active"]]
                stats.update(
                    windows=len(starts),
                    active_windows=len(totals),
                    hits=sum(r["hit"] for r in restarts),
                    doubled=sum(r["doubled"] for r in restarts),
                    breaks=sum(not r["within"] for r in restarts),
                    best=max(totals, default=None),
                    worst=min(totals, default=None),
                    median=median(totals) if totals else None,
                )
                run["windows"] = restarts
                yield scope, arm, str(scale), run
