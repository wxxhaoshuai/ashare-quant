"""Recompute paper-day fills from the recorded public ticks without the matching engine."""

from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal

from alpha.common import guard
from alpha.safeguard import SESSION
from forward import BENCH
from forward.clock_cn import parse
from forward.journal import unpack


def charge(value, rate):
    return int(
        (Decimal(value) * Decimal(rate)).to_integral_value(rounding=ROUND_HALF_UP)
    )


def validate_fill(f, last, q, cfg):
    n = f["qty"]
    px = q["ask"]
    code = f["code"]
    t = parse(f["at"])
    age = int((t - parse(q["stamp"])).total_seconds())
    gap = int((parse(q["stamp"]) - parse(last["stamp"])).total_seconds())
    guard(
        f["side"] == "buy"
        and q["code"] == code == last["code"]
        and f["at"][:10] == SESSION
        and "09:30:00" <= f["at"][11:19] < cfg["match_until"]
        and q["stamp"][:10] == last["stamp"][:10] == SESSION
        and last["stamp"][11:19] >= "09:30:00"
        and f["stamp"] == q["stamp"]
        and q["source"] == last["source"] == f["source"]
        and q["prev"] == last["prev"]
        and 0 < gap <= cfg["max_quote_gap"]
        and 0 <= age <= cfg["max_quote_age"],
        "成交时点或同源报价不完整",
    )
    shares = q["volume"] - last["volume"]
    if q["source"] == "tencent" and not code.startswith("sh.688"):
        shares -= 100
    cash = q["amount"] - last["amount"]
    limit = (
        min(shares, ((cash - 1) * 100) // q["upper"]) * cfg["participation_pct"] // 100
    )
    guard(
        limit == f["volume_cap"]
        and 0 < n <= min(q["ask_size"], limit)
        and f["ask_size"] == q["ask_size"]
        and 0 < px == f["price"] == f["ask"] < q["upper"]
        and f["last"] == q["last"]
        and (n >= 200 if code.startswith("sh.688") else n % 100 == 0),
        "盘口、数量或新增成交参与约束不符",
    )
    amount = px * n
    fee = {
        "commission": max(500, charge(amount, "0.0003")),
        "transfer": charge(amount, "0.00001"),
        "stamp": 0,
        "impact": charge(amount, "0.0005"),
    }
    guard(
        fee == f["fees"] and sum(fee.values()) == f["cost"] and amount == f["gross"],
        "模拟费用构成或成交金额不一致",
    )
    return age, gap


def capacity(fills, names):
    shared = defaultdict(list)
    for f in fills:
        shared[(f["at"], f["code"])].append(f)
    pairs = []
    for (t, c), items in sorted(shared.items()):
        first = items[0]
        guard(
            len({f["arm"] for f in items}) == len(items)
            and len(
                {
                    (f["ask_size"], f["volume_cap"], f["price"], f["stamp"])
                    for f in items
                }
            )
            == 1,
            "同一轮同一标的成交的市场条件不一致",
        )
        if len(items) < 2:
            continue
        n = sum(f["qty"] for f in items)
        ask, limit = first["ask_size"], first["volume_cap"]
        pairs.append(
            {
                "at": t,
                "name": names[c]["name"],
                "code": c,
                "arms": [f["arm"] for f in items],
                "total": n,
                "ask": ask,
                "limit": limit,
                "over_book": n > ask,
                "over_flow": n > limit,
            }
        )
    return {
        "events": len(shared),
        "shared": len(pairs),
        "over": sum(i["over_book"] or i["over_flow"] for i in pairs),
        "book": sum(i["over_book"] for i in pairs),
        "flow": sum(i["over_flow"] for i in pairs),
        "details": pairs,
    }


def inspect(db, s, plan, fills):
    """First session only. Each fill requires a preceding same-source clean observation."""
    if not fills:
        return None
    group = defaultdict(list)
    for f in fills:
        group[f["at"]].append(f)
    cash = dict.fromkeys(s["books"], s["start"])
    seen = {}
    ages = []
    deltas = []
    count = Counter()
    for stamp, kind, buf in db.execute(
        "SELECT stamp,kind,payload FROM events WHERE stamp<=? ORDER BY seq",
        (max(group),),
    ):
        if kind != "sample":
            seen.clear()
            continue
        rows = unpack(buf)["quotes"]
        if stamp in group:
            guard(BENCH in rows, "缺失成交基准")
            for f in group.pop(stamp):
                c = f["code"]
                guard(c in seen and c in rows, "缺少可核成交行情")
                age, gap = validate_fill(f, seen[c], rows[c], s["policy"])
                ages.append(age)
                deltas.append(gap)
                k = f["arm"]
                cash[k] -= f["gross"] + f["cost"]
                count[f["id"]] += f["qty"]
                guard(cash[k] == f["cash"] >= 0, "独立现金核对失败")
        seen = rows
    guard(not group and len(ages) == len(fills), "存在未核成交")
    for k, b in s["books"].items():
        guard(
            b["cash"] == cash[k]
            and all(count[o["id"]] == o["filled"] for o in b["orders"]),
            "实际买入数量或余额无法重建",
        )
    return {
        "count": len(ages),
        "quote_age": [min(ages), max(ages)],
        "pair_time": [min(deltas), max(deltas)],
        "origins": dict(Counter(f["source"] for f in fills)),
        "capacity": capacity(fills, plan["stocks"]),
    }
