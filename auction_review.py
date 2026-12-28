"""Independent opening auction reference diagnosis. Never emits an executable quote."""

import sys
from collections import Counter
from http.client import HTTPException
from pathlib import Path
from time import monotonic

from alpha.common import guard, write
from alpha.safeguard import KEY, SESSION, SIGNAL, verify_inputs
from forward import BENCH, quotes
from forward.clock_cn import iso, now, parse
from forward.journal import Journal
from p0.preflight import references

ROOT = Path(__file__).resolve().parent
OPEN = parse(SESSION + "T09:30:00+08:00")
BEGIN = parse(SESSION + "T09:15:00+08:00")
MATCH = parse(SESSION + "T09:25:00+08:00")


def classify(q, expected, at):
    """Return one text category only. No auction row can be used to seed fills."""
    stamp = parse(q.stamp)
    if not BEGIN <= stamp <= at < OPEN:
        return "outside"
    indicative = False
    try:
        quotes._checked(q)
    except ValueError as exc:
        if (
            str(exc) != "买卖报价交叉或锁定"
            or q.bid != q.ask
            or not q.bid
            or stamp >= MATCH
            or q.code == BENCH
        ):
            return "rejected"
        indicative = True
    if abs(q.prev - expected) > int(q.code == BENCH):
        return "different"
    return "indicative" if indicative else "regular"


def analyze(raw, codes, provider, target, at):
    """Validate identities independently, including duplicates, before looking at prev."""
    codes = quotes._validated(codes, provider)
    allowed = {c.replace(".", ""): c for c in codes}
    result = {}
    if (
        not raw
        or len(raw) > quotes.MAX_BYTES
        or raw.split(b";")[-1].strip()
        or len(raw.split(b";")) > 2 * len(codes) + 8
    ):
        return dict.fromkeys(codes, "incomplete")
    for part in raw.split(b";"):
        if not part.strip():
            continue
        match = quotes._RECORDS[provider].fullmatch(
            part.decode("gb18030", errors="replace").strip()
        )
        if not match or match[1] not in allowed:
            return dict.fromkeys(codes, "bad_batch")
        code = allowed[match[1]]
        if code in result:
            result[code] = "duplicate"
            continue
        if "\ufffd" in match[2]:
            result[code] = "bad_text"
            continue
        try:
            q = (
                quotes._tencent(code, match[2].split("~"))
                if provider == "tencent"
                else quotes._sina(code, match[2].split(","))
            )
            result[code] = classify(q, target[code], at)
        except (ValueError, TypeError, ArithmeticError):
            result[code] = "rejected"
    return {c: result.get(c, "missing") for c in codes}


def collect():
    verify_inputs()
    with Journal().snapshot() as j:
        st = j.state()
        guard(
            st["key"] == KEY and st["policy"]["paper_only"] and st["samples"] == 0,
            "只允许在首日开盘前复核",
        )
        expected = references(j.plan())
        watch = set(st["symbols"])
    codes = sorted(expected)
    guard(
        len(codes) == 301 and BENCH in codes and watch <= expected.keys(),
        "监控范围异常",
    )
    dt = now()
    guard(
        BEGIN <= dt < OPEN and (OPEN - dt).total_seconds() > 12,
        "只用于首日开盘集合竞价与开盘前过渡时段",
    )
    out = {
        "asof": iso(dt),
        "signal": SIGNAL,
        "trade": False,
        "codes": len(codes),
        "watch": len(watch),
        "sources": {},
    }
    matched = set(codes)
    for source in ("tencent", "sina"):
        guard(
            dt <= now() < OPEN and (OPEN - now()).total_seconds() > 5,
            "临近开盘，停止检查",
        )
        rows = {}
        deadline = monotonic() + 4
        for i in range(0, len(codes), quotes.BATCH):
            batch = quotes._validated(codes[i : i + quotes.BATCH], source)
            try:
                raw = quotes._bounded_download(batch, deadline, source)
                rows.update(analyze(raw, batch, source, expected, now()))
            except (OSError, TimeoutError, HTTPException, ValueError):
                rows.update(dict.fromkeys(batch, "network"))
        guard(dt <= now() < OPEN, "跨时段报价作废")
        aligned = {
            c for c, status in rows.items() if status in ("indicative", "regular")
        }
        matched &= aligned
        out["sources"][source] = {
            "categories": dict(Counter(rows.values())),
            "aligned": len(aligned),
            "watch_aligned": len(watch & aligned),
            "benchmark": rows[BENCH],
        }
    out.update(both=len(matched), watch_both=len(matched & watch), received=iso(now()))
    return out


def display(result):
    print("集合竞价 · 仅核前收，所有记录均不能用于模拟成交。")
    for src, title in (("tencent", "腾讯"), ("sina", "新浪")):
        part = result["sources"][src]
        equal = part["categories"].get("indicative", 0)
        rest = {
            k: n
            for k, n in part["categories"].items()
            if k not in ("regular", "indicative")
        }
        print(
            f"{title} · 前收核对 {part['aligned']}/{result['codes']} · 同价参考 {equal} · 监控范围 {part['watch_aligned']}/{result['watch']}"
        )
        if rest:
            print("待核类别", rest)
    print(
        f"双源参考价通过 {result['both']}/{result['codes']} · 监测范围双源 {result['watch_both']}/{result['watch']} · {result['received']}"
    )
    return 0 if result["both"] == result["codes"] else 3


def preflight():
    """Desktop shortcut only. Preserve the original checks outside this one auction."""
    from alpha import preflight as local
    from p0 import preflight as standard

    if not BEGIN <= now() < MATCH:
        return standard.main(network=True)
    status = local.main()
    if status:
        return status
    try:
        return display(collect())
    except (ValueError, OSError) as e:
        print("无法核对集合竞价，请在集合竞价后再查。", str(e)[:180])
        return 3


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        raise SystemExit(preflight())
    result = collect()
    path = (
        ROOT
        / "artifacts/paper_readiness/20261228"
        / ("auction" + result["asof"][11:19].replace(":", "") + ".json")
    )
    write(path, result, sealed=True)
    raise SystemExit(display(result))
