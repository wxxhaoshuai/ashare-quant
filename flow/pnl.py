"""Independent daily attribution of the frozen continuous ledgers in integer fen."""

from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import pandas as pd

from growth.design import load
from ingest import ROOT, sha
from reconcile import checked, independent_fees
from universe import calendar

FEES = ("commission", "transfer", "stamp", "impact")
TABLES = ("nav", "holdings", "orders", "distributions")


def _by_day(frame):
    events = defaultdict(list)
    for x in frame.itertuples(index=False):
        events[x.date].append(x)
    return events


def _period(start, end, price, dividend, cost):
    net = price + dividend - cost
    checked(net == end - start, "盈亏分解与权益变化不符")
    return {
        "start_fen": start,
        "end_fen": end,
        "price_fen": price,
        "dividend_fen": dividend,
        "cost_fen": cost,
        "net_fen": net,
    }


def _successors(actions):
    """Join economic identities only when this account actually exchanged shares."""
    legs = [a for a in actions.itertuples(index=False) if a.kind != "distribution"]
    specs = {
        x["effective"]: x
        for name in ("growth/merger.json", "conversions.json")
        for x in load(ROOT / name)
    }
    successor = {}
    checked(len(legs) % 2 == 0, "换股记录缺少配对")
    for old, new in zip(legs[::2], legs[1::2], strict=True):
        spec = specs.get(old.date)
        checked(
            spec
            and old.kind == "conversion_out"
            and new.kind == "conversion_in"
            and spec["old"] == old.code
            and spec["new"] == new.code
            and old.date == new.date
            and old.listed == new.listed == spec["tradeable"]
            and old.shares > 0
            and old.shares == -old.delta
            and new.code != old.code
            and new.delta == int(Decimal(spec["ratio"]) * old.shares)
            and not any((old.gross, old.reserve, new.gross, new.reserve))
            and old.code not in successor
            and new.code not in successor,
            "换股代码、数量或日期不符",
        )
        successor[old.code] = new.code
    # Change ticker on the entire history, preserving any pre-existing successor lot.
    for code, target in successor.items():
        while target in successor:
            target = successor[target]
        successor[code] = target
    return successor


def _rebuild(nav, holdings, orders, distributions, *, start, multiple):
    """Reconstruct aggregate and security P&L separately, including unsettled cash."""
    checked(
        not nav.empty and nav.date.is_unique and nav.date.is_monotonic_increasing,
        "净值日期重复或错序",
    )
    cfg = load(ROOT / "experiment.json")
    successor = _successors(distributions)
    positions, trades, flows = map(_by_day, (holdings, orders, distributions))
    qty = Counter()
    pending = Counter()
    issuer = Counter()
    costs = Counter()
    equity = cash = anchor = start
    market = price = dividends = reserved = 0
    yearly = []
    year = None
    subtotal = Counter()
    for snap in nav.itertuples(index=False):
        day = snap.date
        if year != day[:4]:
            if year:
                yearly.append({"year": year, **_period(anchor, equity, **subtotal)})
            year = day[:4]
            anchor = equity
            subtotal.clear()
        net_div = expense = spent = 0
        for f in flows.pop(day, []):
            checked(
                f.shares == qty[f.code]
                and f.pay >= day
                and min(f.gross, f.reserve) >= 0,
                "分派基数或到账日不符 " + day,
            )
            qty[f.code] += f.delta
            if not qty[f.code]:
                del qty[f.code]
            dividend = f.gross - f.reserve
            dividends += f.gross
            reserved += f.reserve
            net_div += dividend
            pending[f.pay] += dividend
            issuer[f.code] += dividend
        for o in trades.pop(day, []):
            n = o.filled
            if n:
                checked(
                    o.signal < day
                    and o.reason == "filled"
                    and n == o.requested
                    and o.price > 0,
                    "成交方向或时点异常 " + day,
                )
                fees = independent_fees(day, n, o.price, cfg, multiple)
                checked(
                    all(getattr(o, k) == v for k, v in fees.items()),
                    "费用复算不符 " + day,
                )
                costs.update(fees)
                charge = sum(fees.values())
                expense += charge
                spent += n * o.price
                cash -= n * o.price + charge
                issuer[o.code] -= n * o.price + charge
                qty[o.code] += n
                checked(qty[o.code] >= 0 and cash >= 0, "卖空或透支 " + day)
                if not qty[o.code]:
                    del qty[o.code]
            else:
                checked(
                    o.reason != "filled" and not any(getattr(o, k) for k in FEES),
                    "拒单收费 " + day,
                )
            checked(cash == o.cash, "交易后现金不符 " + day)
        cash += pending.pop(day, 0)
        receivable = sum(pending.values())
        checked(all(d > day for d in pending), "未结算的到期应收 " + day)
        marks = positions.pop(day, [])
        seen = set()
        closing = 0
        for h in marks:
            checked(
                h.code not in seen
                and qty[h.code] == h.shares > 0
                and h.price > 0
                and h.shares * h.price == h.value,
                "持仓数量或估值不符 " + day,
            )
            seen.add(h.code)
            closing += h.shares * h.price
        checked(
            len(seen) == snap.positions == len(qty)
            and (cash, receivable, closing) == (snap.cash, snap.receivable, snap.market)
            and cash + receivable + closing == snap.equity,
            "现金、应收或持仓对账失败 " + day,
        )
        # Purchases absorb cash; dividends belong to the ex-date, not the payment date.
        change = closing - market - spent
        checked(
            change + net_div - expense == snap.equity - equity, "当日盈亏不符 " + day
        )
        price += change
        subtotal.update(price=change, dividend=net_div, cost=expense)
        market, equity = closing, snap.equity
    checked(not any((positions, trades, flows)), "账本存在净值区间外记录")
    yearly.append({"year": year, **_period(anchor, equity, **subtotal)})
    # Each security's cash flows plus its last mark independently total to the account.
    for h in marks:
        issuer[h.code] += h.value
    totals = Counter()
    for code, net in issuer.items():
        totals[successor.get(code, code)] += net
    checked(sum(totals.values()) == equity - start, "按发行人核算的损益与期末不符")
    ranked = sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))
    result = _period(start, equity, price, dividends - reserved, sum(costs.values()))
    for key in ("price_fen", "dividend_fen", "cost_fen", "net_fen"):
        checked(sum(x[key] for x in yearly) == result[key], "历年盈亏加总不符")
    result.update(
        days=len(nav),
        max_difference_fen=0,
        by_year=yearly,
        top=[{"code": c, "net_fen": v} for c, v in ranked[:5]],
        bottom=[{"code": c, "net_fen": v} for c, v in reversed(ranked[-5:])],
    )
    return result, costs, dividends, reserved


def _statement(folder):
    tables = [folder / (name + ".parquet") for name in TABLES]
    if (folder / "summary.json").exists():
        root = folder
        index = root / "summary.json"
        hashes = load(root / "receipt.json")["tables"]
        keys = ()
    else:
        # The residual experiment binds its ledgers and statements in a shared receipt.
        checked(folder.parents[2].name == "ledgers", "无法定位连续账户摘要")
        root = folder.parents[3]
        index = root / "books.json"
        hashes = load(root / "complete.json")["files"]
        keys = folder.relative_to(root / "ledgers").parts
    for file in [index, *tables]:
        name = str(file.relative_to(root))
        checked(sha(file) == hashes[name], "账本文件指纹变化 " + name)
    statement = load(index)
    for key in keys:
        statement = statement[key]
    return statement["full"]


def attribute(folder):
    """Read and audit one complete continuous account, returning JSON-safe amounts."""
    folder = Path(folder)
    full = _statement(folder)
    checked(
        folder.name in ("standard", "double", "prefunded")
        and full["key"] == "full"
        and full["start_fen"] == 100_000_000,
        "账户口径异常",
    )
    nav, holdings, orders, distributions = (
        pd.read_parquet(folder / (k + ".parquet")) for k in TABLES
    )
    days = [d for d in calendar() if full["anchor"] < d <= full["last"]]
    checked(nav.date.tolist() == days, "连续账户交易日不完整")
    result, costs, gross, reserve = _rebuild(
        nav,
        holdings,
        orders,
        distributions,
        start=full["start_fen"],
        multiple=2 if folder.name == "double" else 1,
    )
    checked(
        (full["first"], full["last"]) == (nav.date.iloc[0], nav.date.iloc[-1])
        and all(result[k] == full[k] for k in ("days", "end_fen", "cost_fen"))
        and all(costs[k] == full["costs"][k] for k in FEES)
        and (len(orders), int(orders.filled.ne(0).sum()))
        == (full["orders"], full["fills"])
        and (gross, reserve) == (full["gross_dividends"], full["dividend_reserve"]),
        "盈亏复算与连续账户摘要不符",
    )
    return result
