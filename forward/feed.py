"""Read-through quotes and a separate pre-market connectivity check. No matching here."""

from dataclasses import asdict

from forward import BENCH, HOME
from forward.clock_cn import LIVE, iso, now, parse, phase
from forward.execution import check_quote
from forward.quotes import fetch
from forward.util import check, digest, dump, read, sealed


def read_live(symbols, cfg, *, clock=now, get=fetch, preferred="tencent"):
    """Try the alternate provider only for unavailable or stale instruments."""
    prior = clock()
    segment = phase(prior)
    if segment not in LIVE and segment != "after":
        return {}, ["非行情采样时段"]
    backup = "sina" if preferred == "tencent" else "tencent"
    result, issues = get(symbols, timeout=4.0, provider=preferred)
    at = clock()
    settle = segment == "after"
    need = [
        c for c in symbols if c not in result or check_quote(result[c], at, cfg, settle)
    ]
    if need and phase(at) == segment:
        extra, warn = get(need, timeout=4.0, provider=backup)
        issues = list(issues) + list(warn)
        for c, v in extra.items():
            if c in need and not check_quote(v, clock(), cfg, settle):
                result[c] = v
    return result, issues


def compare(plan, groups, at):
    fields = ("last", "prev", "open", "high", "low", "ask", "bid")
    close = {k: v["close"] for k, v in plan["marks"].items()}
    close[BENCH] = plan["details"]["index_close"]
    overlap = set(close)
    report = {
        "measured": iso(at),
        "day": plan["signal"],
        "requested": len(close),
        "sources": {},
    }
    for key, pack in groups.items():
        data = pack["quotes"]
        current = {
            code
            for code, q in data.items()
            if code in close
            and q["code"] == code
            and q["source"] == key
            and q["stamp"][:10] == plan["signal"]
            and q["stamp"][11:19] >= "15:00:00"
            and parse(q["stamp"]) <= at
        }
        overlap &= current
        report["sources"][key] = {
            "received": len(data),
            "dated": len(current),
            "aligned": sum(close[c] == data[c]["last"] for c in current),
            "errors": pack["errors"][:6],
            "received_at": pack["received_at"],
            "first": min((data[c]["stamp"] for c in current), default=None),
            "last": max((data[c]["stamp"] for c in current), default=None),
        }
    check(set(groups) == {"tencent", "sina"}, "来源检查不完整")
    a, b = groups["tencent"]["quotes"], groups["sina"]["quotes"]
    agree = {
        c
        for c in overlap
        if all(a[c][k] == b[c][k] for k in fields)
        and a[c]["last"] == close[c]
        and abs(a[c]["amount"] - b[c]["amount"]) <= 1
        and (c == BENCH or abs(a[c]["volume"] - b[c]["volume"]) <= 100)
    }
    report.update(
        overlap=len(overlap),
        aligned=len(agree),
        different=sorted(set(close) - agree),
        complete=len(agree) == len(close),
    )
    return report


def probe(p):
    """Compare Friday prices/book fields. Save evidence independently from forward trades."""
    day = p["signal"]
    t = now()
    check(
        t.date().isoformat() == day
        or (day < t.date().isoformat() < p["session"])
        or (t.date().isoformat() == p["session"] and t.hour < 9),
        "收盘对照需在下次开盘前执行",
    )
    groups = {}
    symbols = [BENCH, *sorted(p["marks"])]
    for provider in ["tencent", "sina"]:
        raw, errors = fetch(symbols, timeout=22, provider=provider)
        groups[provider] = {
            "received_at": iso(now()),
            "quotes": {c: asdict(q) for c, q in raw.items()},
            "errors": errors,
        }
    at = now()
    summary = compare(p, groups, at)
    data = {"groups": groups, "report": summary}
    key = digest(data)
    root = HOME / "probes" / day
    sealed(root / (key + ".json"), data)
    dump(root / "latest.json", {"file": key})
    print(
        f"{day} 双源收盘与日线一致 {summary['aligned']}/{len(symbols)}，仅测试连接",
        flush=True,
    )
    return summary


def last_probe(p):
    root = HOME / "probes" / p["signal"]
    if not (root / "latest.json").is_file():
        return None
    item = read(root / "latest.json")["file"]
    check(len(item) == 64 and set(item) <= set("0123456789abcdef"), "异常来源凭证")
    data = read(root / (item + ".json"))
    check(
        digest(data) == item
        and compare(p, data["groups"], parse(data["report"]["measured"]))
        == data["report"],
        "收盘探测未能复核",
    )
    return data["report"]
