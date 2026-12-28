"""Measurements of the real paper window, independent of the synthetic rehearsal."""

from math import ceil

from forward import BENCH
from forward.clock_cn import parse, shift
from forward.util import check


def measure_open(s, stamp, valid, capacity, fills):
    day = s["session"]
    if stamp[:10] != day or not "09:30:00" <= stamp[11:19] < s["policy"]["match_until"]:
        return
    if s.get("opening", {}).get("session") != day:
        s["opening"] = {
            "session": day,
            "first": stamp,
            "last": stamp,
            "first_fill": None,
            "rounds": 0,
            "index_updates": 0,
            "paused": 0,
            "liquidity_rounds": 0,
            "symbols": len(s["symbols"]),
            "valid": 0,
            "longest_gap": 0,
            "delays": [0] * (1 + s["policy"]["max_quote_age"]),
            "sources": {"sina": 0, "tencent": 0},
        }
    note = s["opening"]
    prior = note["last"] if note["rounds"] else day + "T09:30:00+08:00"
    note["longest_gap"] = max(
        note["longest_gap"], int((parse(stamp) - parse(prior)).total_seconds())
    )
    note["last"] = stamp
    note["rounds"] += 1
    note["valid"] += len(valid)
    note["index_updates"] += int(s["benchmark_ok"])
    note["paused"] += int(s["paused"])
    note["liquidity_rounds"] += int(s["benchmark_ok"] and any(capacity.values()))
    if fills and not note["first_fill"]:
        note["first_fill"] = stamp
    for q in valid.values():
        secs = int((parse(stamp) - parse(q.stamp)).total_seconds())
        check(0 <= secs < len(note["delays"]), "采样延迟超过上限")
        note["delays"][secs] += 1
        note["sources"][q.source] += 1


def percentile(hist, fraction):
    count = sum(hist)
    if not count:
        return None
    target = ceil(count * fraction)
    for i, n in enumerate(hist):
        target -= n
        if target <= 0:
            return i
    return None


def close_summary(s, received):
    """A closing value recorded at the true receipt time. Never reconstruct intraday points."""
    close = s["confirmed"]
    day = close["day"]
    history = s.setdefault("closes", [])
    prior = history[-1] if history else None
    check(not prior or prior["day"] == shift(day, -1), "日结记录不连续")
    prices = close["prices"]
    row = {
        "day": day,
        "received": received,
        "source": close["source"],
        "index": prices[BENCH],
        "books": {},
    }
    for k, b in s["books"].items():
        equity = b["cash"] + sum(
            pos["qty"] * prices[c] for c, pos in b["positions"].items()
        )
        start = prior["books"][k]["equity"] if prior else s["start"]
        row["books"][k] = {
            "equity": equity,
            "cash": b["cash"],
            "change": equity - start,
            "return": equity / start - 1,
            "fees": b["fees"] - (prior["books"][k]["fees_total"] if prior else 0),
            "fees_total": b["fees"],
            "fills": b["fills"] - (prior["books"][k]["fills_total"] if prior else 0),
            "fills_total": b["fills"],
        }
        if s["day"] == day:
            check(equity == b["equity"], "收盘持仓与账面不一致")
            b["reference"] = start
        elif s["day"] and shift(s["day"], -1) == day:
            b["reference"] = equity
    history.append(row)


def describe(s):
    note = s.get("opening")
    data = {}
    if note and note["session"] == s["session"]:
        data = {k: v for k, v in note.items() if k != "delays"}
        for k, fraction in (("median", 0.5), ("p95", 0.95)):
            data[k] = percentile(note["delays"], fraction)
        data["ratio"] = note["valid"] / (note["rounds"] * note["symbols"])
    books = {}
    for k, b in s["books"].items():
        complete = (
            b["ready"]
            and s["day"]
            and s["confirmed"]["day"] in (s["day"], shift(s["day"], -1))
        )
        ref = b["reference"]
        gross = sum(o["reference"] * o["requested"] for o in b["orders"])
        matching = sum(o["reference"] * o["filled"] for o in b["orders"])
        books[k] = {
            "change": b["equity"] - ref if complete else None,
            "rate": b["equity"] / ref - 1 if complete and ref else None,
            "completion": matching / gross if gross else None,
            "fees": sum(o["fees"] for o in b["orders"]),
            "positions": len(b["positions"]),
        }
    return {"opening": data, "books": books}


def quote_deltas(s, prior, current):
    """Changes for the watch table only. Never infer money flows from the direction of returns."""
    from forward.clock_cn import LIVE, phase
    from forward.execution import check_quote
    from forward.quotes import Quote

    if not prior or not current or current[0] != s["last_sample"]:
        return {}
    x, y = parse(prior[0]), parse(current[0])
    cfg = s["policy"]
    if (
        not 0 < (y - x).total_seconds() <= cfg["max_quote_gap"]
        or phase(y) not in LIVE
        or phase(x) != phase(y)
    ):
        return {}
    result = {}
    for c, record in current[1]["quotes"].items():
        if c == BENCH or c in s["bad"] or c not in prior[1]["quotes"]:
            continue
        a, b = Quote(**prior[1]["quotes"][c]), Quote(**record)
        if (
            check_quote(a, x, cfg)
            or check_quote(b, y, cfg)
            or a.source != b.source
            or a.prev != b.prev
        ):
            continue
        seconds = int((parse(b.stamp) - parse(a.stamp)).total_seconds())
        if (
            not 0 < seconds <= cfg["max_quote_gap"]
            or b.amount < a.amount
            or b.volume < a.volume
        ):
            continue
        result[c] = {
            "seconds": seconds,
            "amount": b.amount - a.amount,
            "delta": b.last - a.last,
        }
    return result
