"""Pre-declared reference allocations for one read-only paper day.

Reduce existing buy quantities only. All states are in memory. No controller, market
requests, writable database connection or alternate execution route.
"""

from copy import deepcopy
from pathlib import Path

from alpha.common import digest, guard, read, sha, write
from alpha.safeguard import INITIAL, KEY, SESSION, verify_inputs
from forward.clock_cn import iso, now, parse
from forward.journal import Journal, evolve, unpack
from forward.reconcile import needed
from ledger import lot_size, tradable_qty

SEAL = Path(__file__).parent / "artifacts/paper_readiness/20261228/controls-v1.json"
RULES = {
    "session": SESSION,
    "key": KEY,
    "event": INITIAL,
    "regime": "stress",
    "finance_group": "J",
    "finance_pct": 20,
    "gross_pct": 40,
    "primary": "收盘扣费盈亏相对原组的差额，另列金融减仓与相近预算缩仓的差额",
    "secondary": "最大已采回撤、成交分笔成本、金融和股票收盘市值、开盘采样覆盖",
    "interpretation": "单日运行和风险诊断，无升格、选优或交易用途",
    "trade": False,
}
MODES = ("finance", "uniform", "pressure")


def value(orders):
    return sum(o["reference"] * o["requested"] for o in orders)


def prorate(orders, budget):
    """Round down to lots, then try one extra lot by largest unmet lot fraction."""
    orders = deepcopy(orders)
    full = value(orders)
    guard(
        budget >= 0
        and all(
            o["requested"] > 0
            and o["side"] == "buy"
            and o["reference"] > 0
            and not o["filled"]
            for o in orders
        ),
        "只允许对初始买入计划缩量",
    )
    if full <= budget:
        return orders
    slack = budget
    remainders = []
    for o in orders:
        c, px = o["code"], o["reference"]
        old = o["requested"]
        minimum, step = lot_size(c)
        want = old * budget
        n = tradable_qty(c, want // full)
        o["requested"] = n
        slack -= n * px
        inc = step if n else minimum
        if n + inc <= old and want > n * full:
            remainders.append((-(want - n * full) / inc, c, inc, o))
    for _, _, inc, o in sorted(remainders):
        delta = inc * o["reference"]
        if delta <= slack:
            slack -= delta
            o["requested"] += inc
    guard(slack == budget - value(orders) and slack >= 0, "金额超出初始预算")
    return [o for o in orders if o["requested"]]


def limits(s, b):
    original = b["orders"]
    finance = RULES["finance_group"]
    fin = [o for o in original if s["industries"][o["code"]].startswith(finance)]
    capped = prorate(fin, s["start"] * RULES["finance_pct"] // 100)
    pick = {o["code"]: o for o in capped}
    finance_only = [
        pick[o["code"]] if o in fin else o
        for o in original
        if o not in fin or o["code"] in pick
    ]
    return {
        "finance": deepcopy(finance_only),
        "uniform": prorate(original, value(finance_only)),
        "pressure": prorate(original, s["start"] * RULES["gross_pct"] // 100),
    }


def scenarios(first):
    guard(
        first["key"] == KEY
        and first["policy"]["paper_only"]
        and not first["samples"]
        and first["session"] == SESSION
        and first["day"] is None,
        "需要首日未成交状态",
    )
    states = {m: deepcopy(first) for m in MODES}
    for k, b in first["books"].items():
        guard(
            not b["positions"] and not b["fills"] and b["cash"] == first["start"],
            "初始余额不符",
        )
        original = {o["code"]: o["requested"] for o in b["orders"]}
        for m, orders in limits(first, b).items():
            sub = states[m]["books"][k]
            sub["orders"] = orders
            counts = {o["code"]: o["requested"] for o in orders}
            guard(
                all(0 < v <= original[c] for c, v in counts.items()),
                "影子对照只可缩减既有计划",
            )
            for t in sub["targets"]:
                t["delta"] = t["qty"] = counts.get(t["code"], 0)
    return states


def definition(first):
    return {
        "parameters": RULES,
        "source_sha256": sha(Path(__file__)),
        "quantities": {
            m: {
                k: {o["code"]: o["requested"] for o in b["orders"]}
                for k, b in alt["books"].items()
            }
            for m, alt in scenarios(first).items()
        },
    }


def initial(j):
    with j.reader() as db:
        raw = db.execute(
            "SELECT stamp,kind,payload,head FROM events WHERE seq=1"
        ).fetchone()
    stamp, kind, payload, head = raw
    guard(kind == "install" and head == INITIAL, "首条计划不符")
    p = unpack(payload)
    guard(p["details"]["regime"] == RULES["regime"], "初始市场环境不符")
    return evolve(None, kind, p, parse(stamp))[0]


def freeze():
    verify_inputs()
    guard(not SEAL.exists(), "已保存首日研究对照")
    with Journal().snapshot() as j:
        guard(j.head() == (1, INITIAL), "开盘前观察期已结束")
        spec = definition(initial(j))
        dt = iso(now())
        guard(dt < SESSION + "T09:30:00+08:00", "禁止开盘后登记")
        write(SEAL, {"created": dt, "spec": spec, "digest": digest(spec)}, sealed=True)
    print(dt, digest(spec))


def profile(s, b, closed):
    def is_fin(c):
        return s["industries"][c].startswith(RULES["finance_group"])

    orders = b["orders"]
    amount = sum(o["value"] for o in orders)
    fees = sum(o["fees"] for o in orders)
    guard(
        s["start"] - amount - fees == b["cash"] and fees == b["fees"],
        "对照现金或费用不符",
    )
    result = {
        "planned": value(orders),
        "sector": value([o for o in orders if is_fin(o["code"])]),
        "names": len(orders),
        "paid": amount,
        "fees": fees,
        "parts": b["fills"],
        "pnl": None,
        "market": None,
        "fin_market": None,
        "dd": None,
    }
    if closed:
        prices = s["confirmed"]["prices"]
        values = {c: p["qty"] * prices[c] for c, p in b["positions"].items()}
        market = sum(values.values())
        guard(b["cash"] + market == b["equity"], "对照收盘权益不平")
        result.update(
            pnl=b["equity"] - s["start"],
            market=market,
            fin_market=sum(v for c, v in values.items() if is_fin(c)),
            dd=b["max_dd"],
        )
    return result


def compare(j, original, seal):
    """Called only within an already verified, pinned read snapshot."""
    guard(
        original["key"] == KEY
        and original["session"] == SESSION
        and original["policy"]["paper_only"],
        "首日计划与当前样本不符",
    )
    first = initial(j)
    spec = definition(first)
    guard(
        seal["spec"] == spec
        and seal["digest"] == digest(spec)
        and first["created"] <= seal["created"] < SESSION + "T09:30:00+08:00",
        "观察配置、版本、数量或预登记时间不符",
    )
    states = scenarios(first)
    with j.reader() as db:
        for stamp, kind, buf in db.execute(
            "SELECT stamp,kind,payload FROM events WHERE seq>1 ORDER BY seq"
        ):
            guard(kind != "install" and stamp[:10] <= SESSION, "只比较首期首日")
            payload = unpack(buf)
            for alt in states.values():
                obj = payload
                if kind == "reconcile":
                    required = needed(alt)
                    if (
                        alt["confirmed"]["day"] == SESSION
                        or not set(required) <= payload["prices"].keys()
                    ):
                        continue
                    obj = {
                        **payload,
                        "prices": {c: payload["prices"][c] for c in required},
                    }
                evolve(alt, kind, obj, parse(stamp))
    group = {"original": original, **states}
    complete = all(s["confirmed"]["day"] == SESSION for s in group.values())
    if complete:
        prices = {}
        for s in group.values():
            for c in needed(s):
                px = s["confirmed"]["prices"][c]
                if prices.setdefault(c, px) != px:
                    complete = False
    result = {}
    for k in original["books"]:
        rows = {m: profile(s, s["books"][k], complete) for m, s in group.items()}
        for row in rows.values():
            if row["planned"] == rows["original"]["planned"] and not original.get(
                "reconciled"
            ):
                guard(row == rows["original"], "未缩量的对照未还原基准")
        result[k] = rows
    return {
        "created": seal["created"],
        "digest": seal["digest"],
        "closed": complete,
        "books": result,
    }


def read_controls(j, s):
    return compare(j, s, read(SEAL))


if __name__ == "__main__":
    freeze()
