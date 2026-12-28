"""One-shot checks only. Public symbol quotes cannot drive the execution engine here."""

from dataclasses import asdict
from datetime import timedelta

from alpha import preflight as local_health
from alpha import safeguard
from alpha.common import guard, read
from forward import BENCH, feed, quotes
from forward.clock_cn import iso, now, parse
from forward.journal import Journal
from p0 import ROOT

SOURCES = ("tencent", "sina")
OPEN = parse(safeguard.SESSION + "T09:30:00+08:00")
CLOSE = parse(safeguard.SIGNAL + "T15:00:00+08:00")


def references(plan):
    guard(
        plan["signal"] == safeguard.SIGNAL
        and plan["session"] == safeguard.SESSION
        and plan["policy"]["paper_only"] is True,
        "非已核实的首日模拟计划",
    )
    return {
        BENCH: plan["details"]["index_close"],
        **{k: v["close"] for k, v in plan["marks"].items()},
    }


def reference(q, provider, code, at, price):
    """A previous close can be checked even if the pre-open book is blank."""
    if q is None or q.code != code or q.source != provider:
        return "missing"
    try:
        stamp = parse(q.stamp)
    except (TypeError, ValueError):
        return "clock"
    if stamp > at or stamp < CLOSE or stamp >= OPEN:
        return "clock"
    day = stamp.date().isoformat()
    if day == safeguard.SIGNAL:
        return "friday" if q.last == price else "mismatch"
    if day == safeguard.SESSION:
        return "monday" if abs(q.prev - price) <= int(code == BENCH) else "mismatch"
    return "clock"


def probe(plan, watched, *, clock=now, get=quotes.fetch):
    """Always request the entire public index roster, never a list of holdings."""
    close = references(plan)
    codes = [BENCH, *sorted(plan["marks"])]
    guard(
        len(close) == len(codes) and BENCH in watched and set(watched) <= set(close),
        "监测范围或来源缺失",
    )
    start = clock()
    guard(
        CLOSE <= start < OPEN - timedelta(seconds=12),
        "仅供 12 月 25 日收盘至首日开盘前复核",
    )
    groups = {}
    passed = []
    out = {}
    for provider in SOURCES:
        guard(
            start <= clock() < OPEN - timedelta(seconds=5),
            "开盘临近或时钟变化，结束独立报价检查",
        )
        result, errors = get(codes, timeout=4.0, provider=provider)
        at = clock()
        guard(start <= at < OPEN, "开盘或时钟变化，放弃检查结果")
        detail = {c: reference(result.get(c), provider, c, at, close[c]) for c in codes}
        good = {c for c, reason in detail.items() if reason in ("friday", "monday")}
        passed.append(good)
        out[provider] = {
            "received": len(set(result) & set(codes)),
            "aligned": len(good),
            "watch": len(good & set(watched)),
            "monday": sum(x == "monday" for x in detail.values()),
            "friday": sum(x == "friday" for x in detail.values()),
            "benchmark": detail[BENCH],
            "errors": len(errors),
            "issues": {k: v for k, v in detail.items() if k not in good},
        }
        groups[provider] = {
            "quotes": {k: asdict(v) for k, v in result.items() if k in good},
            "received_at": iso(at),
            "errors": errors,
        }
    full = (
        feed.compare(plan, groups, at)
        if all(p["friday"] == len(codes) for p in out.values())
        else None
    )
    both = set.intersection(*passed)
    union = set.union(*passed)
    return {
        "at": iso(at),
        "providers": out,
        "total": len(close),
        "watching": len(watched),
        "watch_both": len(both & set(watched)),
        "watch_either": len(union & set(watched)),
        "both": len(both),
        "either": len(union),
        "friday_fields": None if full is None else full["aligned"],
        "live_check": False,
    }


def describe(result):
    print("独立盘前行情检查 ·", result["at"])
    for key, data in result["providers"].items():
        name = "腾讯" if key == "tencent" else "新浪"
        print(
            f"{name} · 收到 {data['received']} · 周五收盘吻合 {data['friday']} · 周一前收吻合 {data['monday']} · 指数 {data['benchmark']} · 异常批次或记录 {data['errors']}"
        )
        if data["issues"]:
            print(
                "需再核",
                len(data["issues"]),
                "项，前十项",
                list(data["issues"].items())[:10],
            )
    print(
        f"双源参考价通过 {result['both']}/{result['total']} · 监测范围双源 {result['watch_both']}/{result['watching']} · 至少一源 {result['watch_either']}/{result['watching']}"
    )
    if result["friday_fields"] is not None:
        print(f"周五收盘完整字段口径通过 {result['friday_fields']}/{result['total']}")
    print(
        "以上只核对来源与参考价。盘前快照不进入模拟账本，盘中另查时效、连续成交量和对手盘。"
    )


def run():
    safeguard.verify_inputs()
    plan = read(ROOT / "artifacts/forward/signals" / (safeguard.SIGNAL + ".json"))[
        "plan"
    ]
    ref = references(plan)
    guard(len(ref) == 301, "成分股或基准不完整")
    with Journal().snapshot() as view:
        state = view.state()
        watched = state["symbols"]
        guard(
            state["key"] == safeguard.KEY
            and state["session"] == safeguard.SESSION
            and set(watched) == set(state["refs"])
            and all(ref[k] == v for k, v in state["refs"].items()),
            "监测参考价与首期计划有异",
        )
    result = probe(plan, watched)
    describe(result)
    return result


def main(network=False):
    status = local_health.main()
    if network:
        r = run()
        short = r["both"] < r["total"] or r["friday_fields"] not in (None, r["total"])
        if short:
            print("存在待核对项，保留原有风控与拒绝规则。")
            return status or 3
    return status
