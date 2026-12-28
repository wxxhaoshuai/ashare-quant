"""Deterministic, cash-only simulated matching. Inputs are received public quotes, never orders."""

from dataclasses import asdict
from math import isfinite

from forward import BENCH
from forward.clock_cn import LIVE, iso, local, parse, phase, shift
from forward.metrics import close_summary, measure_open
from forward.quotes import Quote
from forward.strategy import check_plan, decide
from forward.util import check, digest
from ledger import charges, price_limits, rounded, tradable_qty

OPEN = "09:30:00"
PENDING = {"open", "partial"}


def new_book(seed):
    return {
        "cash": seed,
        "positions": {},
        "fees": 0,
        "fills": 0,
        "realized": 0,
        "peak": seed,
        "max_dd": 0.0,
        "dd": 0.0,
        "equity": seed,
        "market": 0,
        "reference": seed,
        "ready": True,
        "breached": False,
        "breach_at": None,
        "goal_seen": None,
        "blocked": [],
        "orders": [],
        "targets": [],
    }


def install(s, p, at):
    """Record the whole basket before the simulated session. A late start cannot remake it."""
    stamp = iso(at)
    check_plan(p)
    signal, session = p["signal"], p["session"]
    check(
        signal + "T15:00:00" < stamp[:19] < session + "T" + OPEN,
        "须在信号日收盘后、下个交易日 09:30 前封存，不能补做历史委托",
    )
    cfg = p["policy"]
    if s:
        check(
            s["policy"] == cfg and signal >= s["session"] and stamp >= s["asof"],
            "不能倒退到旧计划或变更运行中账户的本金和规则",
        )
        check(
            all(
                order["status"] not in PENDING
                for b in s["books"].values()
                for order in b["orders"]
            ),
            "上一轮仍有未处理委托",
        )
        # Do not silently convert the signal snapshot into a corporate action.
        for b in s["books"].values():
            for c, pos in b["positions"].items():
                close = s["end_prices"].get(c)
                check(
                    c in p["marks"]
                    and close
                    and close["day"] == signal
                    and close["last"] == p["marks"][c]["close"] == pos["mark"]
                    and c not in s["holds"],
                    "原持仓请先核对收盘价和公司行为 " + c,
                )
            check(b["ready"], "有缺价持仓，先核对收盘")
    else:
        start = cfg["capital_cny"] * 100
        s = {
            "start": start,
            "first_session": session,
            "created": stamp,
            "policy": cfg,
            "books": {k: new_book(start) for k in cfg["profiles"]},
            "paused": False,
            "day": None,
            "end_prices": {},
            "holds": {},
            "first_benchmark": None,
            "last_index": None,
            "samples": 0,
            "first_sample": None,
            "daily_close": None,
            "last_good": None,
        }
    # The four-way financing review is observation only. It never changes the orders.
    universe = {BENCH} | {c for c, row in p["stocks"].items() if row.get("both")}
    for k in s["policy"]["profiles"]:
        b = s["books"][k]
        b.update(decide(p, k, b))
        universe.update(t["code"] for t in b["targets"])
        universe.update(b["positions"])
    # No reference to a later cross-section, including reconstitution dates.
    ref = {k: row["close"] for k, row in p["marks"].items() if k in universe}
    ref[BENCH] = p["details"]["index_close"]
    check(set(ref) == universe, "监测清单缺少收盘价")
    s.update(
        key=digest(p),
        signal=signal,
        session=session,
        asof=stamp,
        prepared_at=stamp,
        symbols=sorted(universe),
        refs=ref,
        confirmed={"day": signal, "prices": ref, "source": "signal"},
        industries={
            k: row["industry"] for k, row in p["marks"].items() if k in universe
        },
        previous={},
        seen={},
        bad={},
        problems=[],
        last_sample=None,
        usable=0,
        benchmark_ok=False,
    )
    return s


def control(s, at, kind):
    stamp = iso(at)
    check(stamp >= s["asof"], "本机时钟倒退，停止变更")
    if kind == "pause":
        s["paused"] = True
    elif kind == "resume":
        s["paused"] = False
    else:
        check(kind == "restart", "控制指令不支持")
    s.update(asof=stamp, previous={}, usable=0, benchmark_ok=False)
    expire(s, stamp, "已过模拟窗口")


def expire(s, stamp, why):
    if stamp[:19] < s["session"] + "T" + s["policy"]["match_until"]:
        return
    for b in s["books"].values():
        for order in b["orders"]:
            if order["status"] in PENDING:
                order.update(status="expired", reason=why + " · " + order["reason"])


def check_quote(q, dt, cfg, settle=False):
    """A dated close may mark a book. Only a recent same-session quote may warm it."""
    try:
        stamp = parse(q.stamp)
        delay = (local(dt) - stamp).total_seconds()
        if q.stamp != iso(stamp) or stamp.date() != local(dt).date():
            return "非当天报价"
        if delay < 0:
            return "报价时间超前"
        if settle:
            if phase(stamp) != "after":
                return "收盘价尚未到达"
        elif phase(dt) not in LIVE or phase(stamp) != phase(dt):
            return "非同一连续竞价时段"
        elif delay > cfg["max_quote_age"]:
            return "报价超时"
        if q.source not in {"tencent", "sina"} or not q.name:
            return "行情来源或名称异常"
        if not all(
            type(n) is int and 0 <= n < 10**17
            for n in (
                q.last,
                q.prev,
                q.volume,
                q.amount,
                q.bid,
                q.ask,
                q.bid_size,
                q.ask_size,
                q.upper,
                q.lower,
                q.high,
                q.low,
                q.open,
            )
        ):
            return "金额或数量精度异常"
        if min(q.last, q.prev, q.volume, q.amount) <= 0:
            return "暂无有效成交"
        if q.low and q.high and not q.low <= q.last <= q.high:
            return "价格超出日内区间"
        if q.code != BENCH:
            lower, upper = price_limits(q.code, q.stamp[:10], q.prev, False)
            if (q.lower, q.upper) != (lower, upper) or not lower <= q.last <= upper:
                return "涨跌停价无法核对"
            if any(v and not lower <= v <= upper for v in (q.ask, q.bid)):
                return "盘口价格越界"
            if q.bid and q.ask and q.bid >= q.ask and not settle:
                return "买卖盘交叉"
    except (TypeError, ValueError, OverflowError):
        return "行情时间或格式异常"
    return ""


def pair(old, q, cfg):
    if not old:
        return 0, "等待第二笔新报价"
    if old["source"] != q.source:
        return 0, "行情源切换，重新观察"
    gap = (parse(q.stamp) - parse(old["stamp"])).total_seconds()
    if (
        phase(parse(q.stamp)) != phase(parse(old["stamp"]))
        or not 0 < gap <= cfg["max_quote_gap"]
    ):
        return 0, "报价间隔过长，重新观察"
    if old["prev"] != q.prev:
        return 0, "前收参考发生变化"
    # Tencent rounds ordinary-share totals to lots. Lower-bound the actual difference.
    rounding = 100 if q.source == "tencent" and not q.code.startswith("sh.688") else 0
    volume = q.volume - old["volume"] - rounding
    turnover = q.amount - old["amount"]
    if volume <= 0 or turnover <= 0:
        return 0, "未观察到新增成交"
    # Conservative amount cap also avoids mistaking a volume unit jump for available size.
    safe = min(volume, max(0, (turnover - 1) * 100 // q.upper))
    return safe * cfg["participation_pct"] // 100, ""


def observe_risk(book, equity, stamp, seed):
    book["peak"] = max(book["peak"], equity)
    book["dd"] = 1 - equity / book["peak"]
    book["max_dd"] = max(book["max_dd"], book["dd"])
    if equity * 4 <= book["peak"] * 3 and not book["breached"]:
        book.update(breached=True, breach_at=stamp)
    if equity >= 2 * seed and not book["goal_seen"]:
        book["goal_seen"] = stamp


def value(book, stamp, seed, can_update=True):
    market = sum(p["qty"] * p["mark"] for p in book["positions"].values())
    equity = market + book["cash"]
    book.update(market=market, equity=equity)
    if can_update:
        observe_risk(book, equity, stamp, seed)
    check(
        equity
        == seed
        + book["realized"]
        + sum(p["qty"] * p["mark"] - p["cost"] for p in book["positions"].values()),
        "持仓成本与实际权益不符",
    )
    check(
        book["cash"] >= 0
        and isfinite(book["max_dd"])
        and all(
            0 <= p["locked"] <= p["qty"]
            and p["qty"] > 0
            and p["mark"] > 0
            and p["cost"] > 0
            for p in book["positions"].values()
        ),
        "模拟持仓或现金越界",
    )


def _lot(order, q, b, cfg, liquidity):
    c = q.code
    buy = order["side"] == "buy"
    price, size = (q.ask, q.ask_size) if buy else (q.bid, q.bid_size)
    if "ST" in q.name.upper() or "退" in q.name or q.name.startswith(("N", "C")):
        return 0, price, "风险或特殊证券"
    if buy and (q.last >= q.upper or price >= q.upper):
        return 0, price, "涨停限制"
    if not buy and (q.last <= q.lower or price <= q.lower):
        return 0, price, "跌停或无买盘"
    if not price or not size:
        return 0, price, "无可用对手盘"
    if abs(price - q.last) > max(2, q.last * 2 // 100):
        return 0, price, "盘口价偏离成交价，等待确认"
    pos = b["positions"].get(c, {"qty": 0, "locked": 0})
    held = pos["qty"]
    capacity = max(0, order["capacity"] - order["value"]) // price
    n = min(order["requested"] - order["filled"], capacity, size, liquidity)
    if buy:
        if b["breached"] or not b["ready"]:
            return 0, price, "达到回撤线或持仓待核对"
        # Do not open an extra name while its predecessor is awaiting a sale.
        if not held and len(b["positions"]) >= cfg["positions"]:
            return 0, price, "等待原持仓卖出"
        room = min(b["cash"], max(0, b["cap"] - b["market"]))
        n = min(n, room // price)
        n = tradable_qty(c, n)
        if n and n * price + charges(q.stamp[:10], n * price, False, cfg).total > room:
            # Reduce once by a conservative upper bound for fees.
            n = tradable_qty(
                c, (room - charges(q.stamp[:10], n * price, False, cfg).total) // price
            )
        if not n and room < price * (200 if c.startswith("sh.688") else 100):
            return 0, price, "现金或仓位上限"
    else:
        available = held - pos["locked"]
        if not available:
            return 0, price, "T+1 可卖数量不足"
        n = tradable_qty(c, min(n, available), held)
    return n, price, "" if n else "盘口量、参与量或容量不足一笔"


def fill(s, arm, book, order, q, at, limit):
    cfg = s["policy"]
    n, price, reason = _lot(order, q, book, cfg, limit)
    if not n:
        order["reason"] = reason
        return None
    stamp = iso(at)
    c = q.code
    pos = book["positions"].get(c)
    buy = order["side"] == "buy"
    gross = n * price
    fee = charges(stamp[:10], gross, not buy, cfg)
    check(
        gross + order["value"] <= order["capacity"]
        and n <= limit
        and order["filled"] + n <= order["requested"],
        "数量或参与上限错误",
    )
    if buy:
        check(gross + fee.total <= book["cash"], "不得透支")
        book["cash"] -= gross + fee.total
        if pos is None:
            pos = book["positions"][c] = {"qty": 0, "locked": 0, "cost": 0}
        pos.update(
            qty=pos["qty"] + n,
            locked=pos["locked"] + n,
            cost=pos["cost"] + gross + fee.total,
            mark=q.last,
            mark_at=q.stamp,
        )
    else:
        check(0 < n <= pos["qty"] - pos["locked"], "卖出超过可用数量")
        if book["cash"] + gross < fee.total:
            order["reason"] = "卖出不足支付费用"
            return None
        basis = rounded(pos["cost"] * n, pos["qty"])
        book["realized"] += gross - fee.total - basis
        book["cash"] += gross - fee.total
        pos["qty"] -= n
        pos["cost"] -= basis
        if not pos["qty"]:
            del book["positions"][c]
    book["fees"] += fee.total
    book["fills"] += 1
    order["filled"] += n
    order["fees"] += fee.total
    order["value"] += gross
    complete = order["filled"] == order["requested"]
    order.update(
        status="filled" if complete else "partial",
        reason="全部成交" if complete else "部分成交，等待下笔行情",
    )
    value(book, stamp, s["start"], book["ready"])
    return {
        "id": order["id"],
        "at": stamp,
        "stamp": q.stamp,
        "code": c,
        "arm": arm,
        "source": q.source,
        "side": order["side"],
        "qty": n,
        "price": price,
        "gross": gross,
        "cost": fee.total,
        "fees": asdict(fee),
        "cash": book["cash"],
        "volume_cap": limit,
        "bid": q.bid,
        "ask": q.ask,
        "bid_size": q.bid_size,
        "ask_size": q.ask_size,
        "lower": q.lower,
        "upper": q.upper,
        "last": q.last,
    }


def _advance_day(s, day):
    if s["day"] == day:
        return
    s.update(
        day=day,
        previous={},
        seen={},
        usable=0,
        benchmark_ok=False,
        bad={},
        daily_close=None,
    )
    for b in s["books"].values():
        b["reference"] = b["equity"]
        for pos in b["positions"].values():
            pos["locked"] = 0


def _bad_reference(s, code, q, day):
    if day == s["session"]:
        expected = s["refs"].get(code)
    else:
        prior = s["end_prices"].get(code, {})
        expected = prior.get("last") if prior.get("day") == shift(day, -1) else None
        # Later ticks for the same session may arrive after the 15:00 close.
        if prior.get("day") == day:
            expected = prior["prev"]
    if expected is None:
        return "前一交易日收盘缺失"
    if abs(expected - q.prev) > (1 if code == BENCH else 0):
        return "前收不同，需核实除权或公司行为"
    return ""


def _quotes(s, at, quotes, settle):
    stamp = iso(at)
    day = stamp[:10]
    covered = {c for b in s["books"].values() for c in b["positions"]}
    allowed = set(s["symbols"])
    old = s["previous"]
    observed, errors, headroom, notes, continuity = {}, {}, {}, {}, {}
    check(set(quotes) <= allowed, "观察清单以外的报价")
    for code in s["symbols"]:
        q = quotes.get(code)
        if q is None:
            errors[code] = "本轮缺少报价"
            continue
        check(isinstance(q, Quote) and q.code == code, "行情代码不一致")
        issue = check_quote(q, at, s["policy"], settle)
        if issue:
            errors[code] = issue
            continue
        previous = old.get(code)
        peak = s["seen"].get(code)
        if (
            code == BENCH
            and (
                day == s["session"]
                or s["end_prices"].get(code, {}).get("day") in {day, shift(day, -1)}
            )
            and _bad_reference(s, code, q, day)
        ):
            errors[code] = "指数前收与已核验收盘不一致"
            continue
        if peak and q.stamp <= peak["stamp"]:
            if q.stamp == peak["stamp"] and q.source == peak["source"]:
                if (q.volume, q.amount, q.last, q.prev) != (
                    peak["volume"],
                    peak["amount"],
                    peak["last"],
                    peak["prev"],
                ):
                    errors[code] = "同一时点行情变动"
                    continue
                if previous and not settle:
                    continuity[code] = previous
                notes[code] = "重复快照，不重复成交"
                if code not in s["holds"]:
                    observed[code] = q
                continue
            errors[code] = "行情时间未前进"
            continue
        # Across providers as well: reject even a small rounding regression until the
        # previous high-water mark is regained. Never reuse already observed turnover.
        if peak and (q.volume < peak["volume"] or q.amount < peak["amount"]):
            errors[code] = "累计量额倒退"
            continue
        # A changed prior price can be a genuine ex-date. Never impute a dividend or split.
        if code != BENCH and (day == s["session"] or code in covered):
            mismatch = _bad_reference(s, code, q, day)
            if mismatch:
                errors[code] = mismatch
                if code in covered:
                    s["holds"][code] = day + " " + mismatch
                continue
        if code in s["holds"]:
            errors[code] = s["holds"][code]
            continue
        rec = asdict(q)
        s["seen"][code] = rec
        observed[code] = q
        if settle:
            s["end_prices"][code] = {
                "day": day,
                "last": q.last,
                "prev": q.prev,
                "stamp": q.stamp,
                "source": q.source,
            }
        elif not s["paused"]:
            continuity[code] = rec
            if code != BENCH:
                headroom[code], notes[code] = pair(previous, q, s["policy"])
        if code == BENCH:
            if not s["first_benchmark"]:
                s["first_benchmark"] = {"last": q.last, "stamp": q.stamp}
            s["last_index"] = {"last": q.last, "stamp": q.stamp}
    fresh_index = BENCH in observed and BENCH not in notes
    if BENCH not in observed:
        # An unavailable index invalidates the entire baseline. An unchanged, recent
        # index still forbids fills on this poll but may anchor the next observation.
        continuity = {}
    s.update(
        previous=continuity, bad=errors, usable=len(observed), benchmark_ok=fresh_index
    )
    if fresh_index:
        s["last_good"] = stamp
    return observed, headroom, notes


def _room_for_name(s, b, order):
    code = order["code"]
    if order["side"] != "buy" or code in b["positions"]:
        return True
    return (
        sum(s["industries"][c] == s["industries"][code] for c in b["positions"])
        < s["policy"]["industry_limit"]
    )


def _reason(s, b, o, quotes, notes, available):
    c = o["code"]
    if s["paused"]:
        return "已暂停模拟撮合"
    if not s["benchmark_ok"]:
        return "缺少新的沪深 300 报价"
    if c not in quotes or c in s["bad"]:
        return s["bad"].get(c, "未收到有效行情")
    if notes.get(c):
        return notes[c]
    if not _room_for_name(s, b, o):
        return "等待行业仓位腾出"
    if not available.get(c):
        return "可见增量不足"
    return ""


def sample(s, at, quotes, problems=()):
    """Advance a deterministic simulated account using only this received batch."""
    stamp = iso(at)
    check(stamp >= s["asof"], "时间倒退")
    day = stamp[:10]
    segment = phase(at)
    expire(s, stamp, "未在当日上午窗口完成")
    s["asof"] = stamp
    settle = segment == "after"
    if settle and s["daily_close"] == day:
        return []
    if day < s["session"] or (segment not in LIVE and not settle):
        s.update(previous={}, usable=0, benchmark_ok=False)
        return []
    _advance_day(s, day)
    s["samples"] += 1
    s["last_sample"] = stamp
    s["first_sample"] = s["first_sample"] or stamp
    s["problems"] = list(problems)[:8]
    seen, cap, notes = _quotes(s, at, quotes, settle)
    active = (
        day == s["session"]
        and segment == "am"
        and OPEN <= stamp[11:19] < s["policy"]["match_until"]
    )
    fills = []
    for k in s["policy"]["profiles"]:
        b = s["books"][k]
        for c, p in b["positions"].items():
            if c in seen:
                p.update(mark=seen[c].last, mark_at=seen[c].stamp)
        b["blocked"] = sorted(set(b["positions"]) - set(seen))
        b["ready"] = not b["blocked"]
        value(b, stamp, s["start"], b["ready"])
        if not active:
            continue
        for order in b["orders"]:
            if order["status"] not in PENDING:
                continue
            code = order["code"]
            cause = _reason(s, b, order, seen, notes, cap)
            if cause:
                order["reason"] = cause
                continue
            f = fill(s, k, b, order, seen[code], at, cap[code])
            if f:
                fills.append(f)
    if settle:
        ready = all(b["ready"] for b in s["books"].values()) and BENCH in seen
        if ready and s["confirmed"]["day"] == shift(day, -1):
            s["daily_close"] = day
            s["confirmed"] = {
                "day": day,
                "prices": {c: q.last for c, q in seen.items()},
                "source": "quotes",
            }
            close_summary(s, stamp)
    if active:
        measure_open(s, stamp, seen, cap, fills)
    return fills
