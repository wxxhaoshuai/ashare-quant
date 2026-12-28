"""A single dated, read-only comparison for 2026-12-29. No scheduler, account writes or broker."""

import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from alpha import ROOT
from alpha.common import digest, guard, read, sha, write
from alpha.safeguard import INITIAL, KEY, SESSION, SIGNAL, verify_inputs
from audit_closing import LATER, LATER_HASH, capture
from forward import BENCH
from forward.clock_cn import iso, now, parse, shift
from forward.execution import check_quote, fill, pair
from forward.journal import Journal, evolve, unpack
from forward.quotes import Quote
from ledger import tradable_qty

NEXT = shift(SESSION)
FOLDER = ROOT / "artifacts/paper_readiness" / NEXT.replace("-", "")
LOCK = FOLDER / "comparison_v1.json"
OPEN = parse(NEXT + "T09:30:00+08:00")
WINDOW = parse(NEXT + "T09:59:00+08:00")
DECISION = parse(NEXT + "T10:00:00+08:00")
END = parse(NEXT + "T10:05:00+08:00")
CFG = {
    "screen": "two_consecutive",
    "breadth": 29,
    "total": 43,
    "max_age": 25,
    "groups": {"price": 2, "combined": 6},
    "fraction": [1, 3],
    "sample_from": iso(WINDOW),
    "decision": iso(DECISION),
    "until_exclusive": iso(END),
    "measure": "当日减仓现金扣费后减卖出部分收盘市值",
    "trade": False,
}


def positions(s):
    return {
        k: {c: p["qty"] for c, p in b["positions"].items()}
        for k, b in s["books"].items()
    }


def definition(s, plan):
    """Use only the prior session's verified close and the unchanged three independent books."""
    guard(
        s["key"] == KEY
        and s["policy"]["paper_only"]
        and s["signal"] == SIGNAL
        and s["session"]
        == s["day"]
        == s["confirmed"]["day"]
        == s["daily_close"]
        == SESSION
        and not s["paused"]
        and not s["holds"],
        "首日收盘或计划还未核准",
    )
    guard(
        all(b["ready"] and not b["breached"] for b in s["books"].values()),
        "账本或风险状态待核",
    )
    held = positions(s)
    names = sorted(set().union(*(set(group) for group in held.values())))
    guard(
        len(names) == CFG["total"] and sum(map(len, held.values())) == 59,
        "持仓范围发生变化",
    )
    at, quotes, rejected = capture(LATER, LATER_HASH, plan)
    guard(not any(rejected.values()), "需两处完整行情")
    prices = {c: s["confirmed"]["prices"][c] for c in [BENCH, *names]}
    guard(
        all(
            quotes[src][c][0][-1] == price
            for src in quotes
            for c, price in prices.items()
        ),
        "收盘与基准不符",
    )
    _, _, high, low, _ = quotes["sina"][BENCH][0]
    a = s["books"]["price"]["positions"]
    winners = sorted(a, key=lambda c: (a[c]["cost"] - a[c]["qty"] * prices[c], c))[:3]
    finance = sorted(
        c for c in held["combined"] if plan["stocks"][c]["industry"].startswith("J")
    )
    guard(
        len(finance) == 8
        and all(a[c]["cost"] < a[c]["qty"] * prices[c] for c in winners),
        "研究分组异常",
    )
    groups = {"price": winners, "combined": finance}
    sizes = {
        k: {c: tradable_qty(c, held[k][c] // 3) for c in g} for k, g in groups.items()
    }
    guard(
        all(0 < n < held[k][c] for k, g in sizes.items() for c, n in g.items()),
        "减仓量越界",
    )
    return {
        "version": "2026-12-29.v1",
        "prior": SESSION,
        "session": NEXT,
        "key": KEY,
        "method": sha(Path(__file__)),
        "ledger": sha(ROOT / "ledger.py"),
        "reference": sha(ROOT / "audit_closing.py"),
        "source": LATER_HASH,
        "received": iso(at),
        "config": CFG,
        "positions": held,
        "prices": prices,
        "high": high,
        "low": low,
        "groups": groups,
        "limits": sizes,
        "policy": s["policy"],
    }


def register():
    verify_inputs()
    with Journal().snapshot() as v:
        audit = v.verify()
        s = v.state()
        spec = definition(s, v.plan())
        guard(
            audit["plans"] == 1
            and audit["max_error_fen"] == 0
            and audit["fills"] == 78,
            "首日成交复核异常",
        )
        stamp = now()
        guard(
            parse(s["asof"]) <= stamp < OPEN and not LOCK.exists(), "登记已截止或已完成"
        )
        row = {
            "created": iso(stamp),
            "events": audit["events"],
            "head": audit["head"],
            "spec": spec,
            "digest": digest(spec),
        }
        write(LOCK, row, sealed=True)
        print(LOCK, row["created"], row["digest"])


def valid_state(spec, s):
    return (
        s["key"] == spec["key"]
        and s["day"] == NEXT
        and s["policy"] == spec["policy"]
        and s["policy"]["paper_only"]
        and s["confirmed"]["day"] == SESSION
        and not s["paused"]
        and not s["holds"]
        and s["benchmark_ok"]
        and all(b["ready"] and not b["breached"] for b in s["books"].values())
        and positions(s) == spec["positions"]
        and all(
            pos["locked"] == 0
            for b in s["books"].values()
            for pos in b["positions"].values()
        )
    )


def frame(spec, s, at, raw):
    """Return None for an incomplete round. Never drop invalid stocks from the denominator."""
    if not valid_state(spec, s):
        return None
    out = {}
    for c, close in spec["prices"].items():
        if c not in raw or c in s["bad"]:
            return None
        q = Quote(**raw[c])
        if (
            q.code != c
            or q.prev != close
            or check_quote(q, at, spec["policy"])
            or s["seen"].get(c) != raw[c]
            or (at - parse(q.stamp)).total_seconds() > CFG["max_age"]
        ):
            return None
        out[c] = q
    return at, out


def signal(spec, observations):
    unavailable = {"state": "unavailable", "cuts": {}, "breadth": []}
    if len(observations) != 2 or not all(observations):
        return unavailable
    (first, a), (second, b) = observations
    if not (
        WINDOW <= first < second < DECISION
        and (DECISION - second).total_seconds() <= CFG["max_age"]
        and (second - first).total_seconds() <= spec["policy"]["max_quote_gap"]
        and a.keys() == b.keys() == spec["prices"].keys()
    ):
        return unavailable
    for c, x in a.items():
        y = b[c]
        if (
            x.source != y.source
            or x.code != c
            or y.code != c
            or x.prev != y.prev
            or y.prev != spec["prices"][c]
            or not 0 <= (DECISION - parse(y.stamp)).total_seconds() <= CFG["max_age"]
            or x.stamp > y.stamp
            or x.volume > y.volume
            or x.amount > y.amount
            or (x.stamp == y.stamp and x != y)
            or (c == BENCH and x.stamp == y.stamp)
        ):
            return unavailable
    xs = [a, b]
    down = [{c for c, q in row.items() if c != BENCH and q.last < q.prev} for row in xs]
    up = [sum(c != BENCH and q.last > q.prev for c, q in row.items()) for row in xs]
    result = {
        "state": "mixed",
        "cuts": {},
        "at": [iso(first), iso(second)],
        "index": [row[BENCH].last for row in xs],
        "breadth": [{"down": len(d), "up": u} for d, u in zip(down, up, strict=True)],
    }
    if min(result["index"]) > spec["high"] and min(up) >= CFG["breadth"]:
        result["state"] = "strong"
    if max(result["index"]) < spec["low"] and min(map(len, down)) >= CFG["breadth"]:
        result["state"] = "weak"
        for k, codes in spec["groups"].items():
            weak = [
                c
                for c in codes
                if all(c in d for d in down) and a[c].stamp < b[c].stamp
            ]
            if len(weak) >= CFG["groups"][k]:
                result["cuts"][k] = {c: spec["limits"][k][c] for c in weak}
    return result


def orders(spec, cuts, books):
    out = {}
    for k, group in cuts.items():
        capacity = {o["code"]: o["capacity"] for o in books[k]["orders"]}
        guard(k in spec["limits"] and len(group) >= CFG["groups"][k], "减仓分组异常")
        out[k] = []
        for c, qty in group.items():
            guard(
                qty == spec["limits"][k][c] and 0 < qty <= spec["positions"][k][c] // 3,
                "对照股数异常",
            )
            out[k].append(
                {
                    "code": c,
                    "side": "sell",
                    "requested": qty,
                    "filled": 0,
                    "value": 0,
                    "fees": 0,
                    "capacity": capacity[c],
                    "reason": "无合格报价",
                    "status": "open",
                    "id": f"review/{NEXT}/{k}/{c}",
                }
            )
    return out


def replay(spec, ticks):
    """Compare one alternative against unchanged holdings. Mutate only private in-memory books."""
    observations = deque(maxlen=2)
    decision = None
    prior = None
    trial = {}
    baskets = {}
    sales = []
    closed = None
    reasons = Counter()
    checked = Counter()
    for at, kind, s, raw in ticks:
        if at >= OPEN and s["day"] and s["day"] > NEXT:
            break
        if s["confirmed"]["day"] == NEXT:
            closed = s["confirmed"]["prices"]
        if not WINDOW <= at < END:
            continue
        current = frame(spec, s, at, raw) if kind == "sample" else None
        if at < DECISION:
            observations.append(current)
            continue
        if decision is None:
            decision = signal(spec, list(observations))
        if not decision["cuts"]:
            continue
        if current is None:
            reasons["数据或风控待核，本轮不成交"] += 1
            prior = None
            continue
        if not trial:
            trial = deepcopy(s["books"])
            baskets = orders(spec, decision["cuts"], trial)
        if prior:
            before, after = prior[1], current[1]
            if (
                before[BENCH].source == after[BENCH].source
                and before[BENCH].stamp < after[BENCH].stamp
                and parse(before[BENCH].stamp) >= DECISION
            ):
                for k, rows in baskets.items():
                    book = trial[k]
                    for code, pos in book["positions"].items():
                        pos["mark"] = after[code].last
                    for order in rows:
                        if order["status"] == "filled":
                            continue
                        c = order["code"]
                        if parse(before[c].stamp) < DECISION:
                            continue
                        cap, why = pair(asdict(before[c]), after[c], spec["policy"])
                        if why:
                            if why == "未观察到新增成交":
                                checked[k, c] += 1
                            reasons[why] += 1
                            continue
                        checked[k, c] += 1
                        f = fill(s, k, book, order, after[c], at, cap)
                        if f:
                            sales.append(f)
                        else:
                            reasons[order["reason"]] += 1
        prior = current
    if decision is None:
        decision = signal(spec, list(observations))
    delta = None
    skipped = {
        k: [c for c in group if not checked[k, c]]
        for k, group in decision["cuts"].items()
        if any(not checked[k, c] for c in group)
    }
    if skipped:
        reasons["触发后缺少合格报价对，整组结果不计分"] += len(skipped)
    if closed and decision["state"] != "unavailable":
        delta = {k: 0 for k in spec["positions"]}
        for f in sales:
            delta[f["arm"]] += f["gross"] - f["cost"] - f["qty"] * closed[f["code"]]
            guard(
                f["side"] == "sell" and DECISION < parse(f["at"]) < END,
                "对照时间或方向异常",
            )
        for k in skipped:
            delta[k] = None
    return {
        "trade": False,
        "date": NEXT,
        "unverified": skipped,
        "decision": decision,
        "sales": sales,
        "unfilled": {
            arm: {
                c: n
                - sum(f["qty"] for f in sales if f["arm"] == arm and f["code"] == c)
                for c, n in rows.items()
            }
            for arm, rows in decision["cuts"].items()
        },
        "cost_fen": sum(f["cost"] for f in sales),
        "notes": dict(reasons),
        "delta_fen": delta,
    }


def evaluate():
    verify_inputs()
    lock = read(LOCK)
    spec = lock["spec"]
    guard(
        digest(spec) == lock["digest"]
        and spec["method"] == sha(Path(__file__))
        and spec["ledger"] == sha(ROOT / "ledger.py")
        and spec["reference"] == sha(ROOT / "audit_closing.py")
        and spec["config"] == CFG
        and spec["session"] == NEXT
        and parse(lock["created"]) < OPEN,
        "对照规则变化",
    )
    guard(now() >= END, "尚未到复盘时点")
    with Journal().snapshot() as v, v.reader() as conn:
        v.verify()
        guard(
            conn.execute("SELECT head FROM events WHERE seq=1").fetchone() == (INITIAL,)
            and conn.execute(
                "SELECT head FROM events WHERE seq=?", (lock["events"],)
            ).fetchone()
            == (lock["head"],),
            "账本起点不符",
        )
        plan = unpack(
            conn.execute(
                "SELECT payload FROM events WHERE seq=1 AND kind='install'"
            ).fetchone()[0]
        )
        s = None
        for _, stamp, kind, buf in conn.execute(
            "SELECT seq,stamp,kind,payload FROM events WHERE seq<=? ORDER BY seq",
            (lock["events"],),
        ):
            s, _ = evolve(s, kind, unpack(buf), parse(stamp))
        guard(definition(s, plan) == spec, "封存持仓和行情不一致")

        def stream():
            nonlocal s
            for stamp, kind, buf in conn.execute(
                "SELECT stamp,kind,payload FROM events WHERE seq>? ORDER BY seq",
                (lock["events"],),
            ):
                at = parse(stamp)
                if s["confirmed"]["day"] == NEXT:
                    break
                if stamp[:10] > NEXT and kind not in {"reconcile", "restart"}:
                    break
                raw = unpack(buf)
                s, real = evolve(s, kind, raw, at)
                guard(not real and s["key"] == KEY, "原账户已发生交易或切换计划")
                yield at, kind, s, raw.get("quotes", {})

        result = replay(spec, stream())
        result.update(plan=lock["digest"], asof=iso(now()))
    write(ROOT / "reports/trial_20261229.json", result)
    print(
        result["decision"],
        "独立模拟卖出",
        len(result["sales"]),
        "笔，收盘相对差额（分）",
        result["delta_fen"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只读相对收益对照，不写模拟账本。")
    parser.add_argument("action", choices=["register", "review"])
    args = parser.parse_args()
    (register if args.action == "register" else evaluate)()
