"""Verified signal-day 5-minute snapshots, isolated from every simulated account.

First run python -s -m alpha.minute_source --fetch to populate the serial source cache.
Then python -s -m alpha.intraday build. No network access in build/load/verify.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from alpha import minute_factors as mf
from alpha.minute_source import (
    BASE,
    SEGMENTS,
    SHADOW_DAY,
    SHADOW_PRIOR,
    SHADOW_SESSION,
    START,
    STOP,
    batch_keys,
    read_source,
    require,
    shadow_inputs,
    source_path,
    stocks,
)
from ingest import ROOT, sha, write_json

LIBRARY = BASE / "library"
BOUNDS = [a for a, _ in SEGMENTS]
VERSION = "intraday-5m-v1"
KEYS = ["signal", "code"]
# Identity of the three existing read-only sources. Never unpack prediction or outcome columns.
PRIOR = {
    "artifacts/flow/scores.parquet": "1ad5d9b80d013c28ff064b06300b5bfc28ffe3950e0a32d9533620b29fd2f757",
    "data/dev/bars.parquet": "ab724b1228f86236d455137cf2f549fc1a27bf186900af59187f0e3d6da02068",
    "data/all/bars.parquet": "f4c22ce6029ee098dfaa294172d253ed3f9556296fa2757182052ccef4e4e6a6",
}
DAILY = ["open", "high", "low", "close", "volume", "amount"]


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf8")
    ).hexdigest()


def _base(first):
    require(first in BOUNDS, "起始日期不在预设区间")
    for path, d in PRIOR.items():
        require(sha(ROOT / path) == d, "历史原件有改动 " + path)
    x = stocks()
    x = x.loc[x.signal >= first].reset_index(drop=True)
    require(x.signal.max() == STOP and not x.empty, "信号区间为空")
    return x


def _daily(x):
    bars = []
    for segment in ("dev", "all"):
        selection = (
            x["sample"].eq("dev")
            if segment == "dev"
            else x["sample"].isin(["recent", "snapshot"])
        )
        if not selection.any():
            continue
        left, right = x.loc[selection, "signal"].agg(["min", "max"])
        rows = pd.read_parquet(
            ROOT / "data" / segment / "bars.parquet",
            filters=[("date", ">=", left), ("date", "<=", right)],
            columns=["date", "code", "tradestatus", "open_active", *DAILY],
        )
        bars.append(rows.rename(columns={"date": "signal"}))
    return _daily_map(x, pd.concat(bars, ignore_index=True))


def _daily_map(x, bars):
    ref = x[KEYS].merge(bars, how="left", on=KEYS, validate="one_to_one")
    values = ref[DAILY].to_numpy(dtype=float)
    require(
        np.isfinite(values).all()
        and (values > 0).all()
        and ref.tradestatus.eq(True).all()
        and ref.open_active.eq(True).all()
        and not ref.duplicated(KEYS).any()
        and ref.high.ge(ref[["open", "close"]].max(axis=1)).all()
        and ref.low.le(ref[["open", "close"]].min(axis=1)).all(),
        "日线缺失、停牌或价量异常",
    )
    result = {}
    for signal, code, *record in ref[KEYS + DAILY].itertuples(index=False, name=None):
        result.setdefault(code, {})[signal] = record
    return result


def _bound(first=None):
    if first is None:
        first = next(
            (x for x in reversed(BOUNDS) if (LIBRARY / x / "manifest.json").exists()),
            None,
        )
    require(first in BOUNDS, "未找到可用的分钟数据归档，请先运行 alpha.intraday build")
    return first


def _source_record(path):
    meta = path.with_suffix(".json")
    row = json.loads(meta.read_bytes())
    return {
        "file": path.relative_to(BASE).as_posix(),
        "sha256": row["sha256"],
        "receipt": sha(meta),
        "rows": row["rows"],
        "retrieved": row["retrieved"],
        "sdk": row["sdk"],
    }


def _archive(first):
    if first == SHADOW_DAY:
        return BASE / "shadow" / SHADOW_DAY / "library"
    require(first in BOUNDS, "非法历史分段")
    return LIBRARY / first


def _rebuild(first, *, progress=False):
    if first == SHADOW_DAY:
        x, bars = shadow_inputs()
        daily = _daily_map(x, bars.rename(columns={"date": "signal"}))
    else:
        x = _base(first)
        daily = _daily(x)
    jobs = list(batch_keys(x, first))
    missing = [
        source_path(c, a, b).name + " " + c
        for c, a, b, _ in jobs
        if not source_path(c, a, b).is_file()
        or not source_path(c, a, b).with_suffix(".json").is_file()
    ]
    require(
        not missing, f"尚缺 {len(missing)} 个原始区间，不能发布。例如 {missing[:3]}"
    )
    pieces = []
    inputs = []
    for n, (code, left, right, days) in enumerate(jobs, 1):
        path = source_path(code, left, right)
        f = read_source(path)
        record = _source_record(path)
        require(
            record["rows"] == len(f)
            and not f.empty
            and f.date.iloc[0] == left
            and f.date.iloc[-1] == right,
            "数据区间不完整 " + record["file"],
        )
        part = mf.extract(f, code, days, daily[code])
        pieces.append(part)
        inputs.append(record)
        if progress and (n % 100 == 0 or n == len(jobs)):
            print(f"复核分钟原件 {n}/{len(jobs)}", flush=True)
    table = (
        pd.concat(pieces, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    )
    require(
        table[KEYS].equals(x[KEYS]) and not table.duplicated(KEYS).any(), "分钟核验错位"
    )
    table.insert(2, "sample", x["sample"])
    return table, inputs


def _summary(table, inputs, first):
    ok = table.reason.eq("ok")
    reject_counts = Counter(table.loc[~ok, "reason"])
    require(
        ok.any()
        and table.loc[ok, "rows"].eq(mf.N).all()
        and table.loc[~ok, list(mf.FACTORS)].isna().all(axis=None)
        and not np.isinf(table[list(mf.FACTORS)].to_numpy()).any(),
        "无可核验的分钟样本或异常样本仍含因子",
    )
    segment = {}
    for name, g in table.groupby("sample", sort=True):
        accepted = g.reason.eq("ok")
        segment[name] = {
            "first": g.signal.min(),
            "last": g.signal.max(),
            "weeks": int(g.signal.nunique()),
            "rows": len(g),
            "valid": int(accepted.sum()),
            "strict_ohlc": int(g["strict"].sum()),
            "coverage": float(accepted.mean()),
        }
    coverage = ok.groupby(table.signal).mean()
    by_year_market = {}
    for (year, market), part in table.groupby(
        [table.signal.str[:4], table.code.str[:2]], sort=True
    ):
        good = part.reason.eq("ok")
        by_year_market[f"{year}_{market}"] = {
            "rows": len(part),
            "valid": int(good.sum()),
            "strict_ohlc": int(part["strict"].sum()),
            "coverage": float(good.mean()),
            "reasons": dict(sorted(Counter(part.loc[~good, "reason"]).items())),
        }
    trade = table.loc[ok, ["volume_fraction", "amount_fraction"]].abs()
    return {
        "version": VERSION,
        "source": "BaoStock",
        "source_url": "https://www.baostock.com/mainContent?file=stockKData.md",
        "sdk": sorted({r["sdk"] for r in inputs}),
        "frequency": "5min",
        "adjustflag": "3",
        "bars_per_day": mf.N,
        "first": table.signal.min(),
        "last": table.signal.max(),
        "request_from": first,
        "retrieved_first": min(r["retrieved"] for r in inputs),
        "retrieved_last": max(r["retrieved"] for r in inputs),
        "source_files": len(inputs),
        "raw_rows": sum(r["rows"] for r in inputs),
        "weeks": int(table.signal.nunique()),
        "symbols": int(table.code.nunique()),
        "rows": len(table),
        "valid": int(ok.sum()),
        "strict_ohlc": int(table["strict"].sum()),
        "coverage": float(ok.mean()),
        "raw_signal_bars": int(table.rows.sum()),
        "valid_bars": int(ok.sum() * mf.N),
        "rejected": int((~ok).sum()),
        "reasons": dict(sorted(reject_counts.items())),
        "by_sample": segment,
        "by_year_market": by_year_market,
        "weeks_below_80pct": int((coverage < 0.80).sum()),
        "worst_week": str(coverage.idxmin()),
        "min_week_coverage": float(coverage.min()),
        "valid_values": {k: int(table[k].notna().sum()) for k in mf.FACTORS},
        "volume_max_fraction": float(trade.volume_fraction.max()),
        "amount_max_fraction": float(trade.amount_fraction.max()),
        "intraday_first_open_differs": int((ok & table.auction_delta_fen.ne(0)).sum()),
        "definitions": dict(mf.DEFINITIONS),
        "field_hash": _digest(mf.FACTORS),
        "raw_sha256": _digest(inputs),
        "prior": dict(SHADOW_PRIOR if first == SHADOW_DAY else PRIOR),
        "purpose": "shadow" if first == SHADOW_DAY else "history",
        "shadow_session": SHADOW_SESSION if first == SHADOW_DAY else None,
        "audit_file": (_archive(first) / "table.parquet").relative_to(ROOT).as_posix(),
    }


def build(first=START, *, progress=False):
    """Publish a complete predeclared segment atomically. Existing receipts are immutable."""
    require(first in BOUNDS, "起始日期必须使用声明区间")
    return _publish(first, progress=progress)


def build_shadow(*, progress=False):
    return _publish(SHADOW_DAY, progress=progress)


def _publish(first, *, progress):
    root = _archive(first)
    if root.exists():
        return _verify(first, progress=progress)
    dataset, inputs = _rebuild(first, progress=progress)
    meta = _summary(dataset, inputs, first)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix="minute-stage-") as scratch:
        ready = Path(scratch) / "prepared"
        ready.mkdir()
        table = ready / "table.parquet"
        dataset.to_parquet(table, index=False, compression="zstd")
        pd.testing.assert_frame_equal(pd.read_parquet(table), dataset, check_exact=True)
        summary = {**meta, "sha256": sha(table)}
        manifest = {"inputs": inputs, "summary": summary, "receipt": _digest(summary)}
        write_json(ready / "manifest.json", manifest)
        ready.rename(root)
    return summary


def _load(first):
    root = _archive(first)
    manifest = json.loads((root / "manifest.json").read_bytes())
    inputs = manifest["inputs"]
    data = root / "table.parquet"
    meta = manifest["summary"]
    require(
        meta["version"] == VERSION
        and _digest(meta) == manifest["receipt"]
        and sha(data) == meta["sha256"]
        and _digest(inputs) == meta["raw_sha256"]
        and meta["request_from"] == first,
        "分钟库摘要、版本或文件核对失败",
    )
    table = pd.read_parquet(data)
    x = shadow_inputs()[0] if first == SHADOW_DAY else _base(first)
    require(
        table[KEYS + ["sample"]].equals(x[KEYS + ["sample"]])
        and {**_summary(table, inputs, first), "sha256": meta["sha256"]} == meta,
        "分钟归档与周信号错位或指标定义变化",
    )
    return table, inputs, meta


def load(first=None):
    """Return the complete signal universe, fixed descriptors and audit summary, with no labels."""
    return _factors(_bound(first))


def shadow():
    """2026-12-25 signal only, isolated from published history and all account writers."""
    return _factors(SHADOW_DAY)


def _factors(first):
    table, _, meta = _load(first)
    return (
        table[KEYS + list(mf.FACTORS)].copy(),
        {k: dict(v) for k, v in mf.FACTORS.items()},
        meta,
    )


def verify(first=None, *, progress=False):
    """Recompute the entire table from unadjusted originals and check it exactly."""
    return _verify(_bound(first), progress=progress)


def verify_shadow(*, progress=False):
    return _verify(SHADOW_DAY, progress=progress)


def _verify(first, *, progress):
    table, inputs, meta = _load(first)
    reconstructed, sources = _rebuild(meta["request_from"], progress=progress)
    require(inputs == sources, "分钟原件或来源清单发生变化")
    pd.testing.assert_frame_equal(reconstructed, table, check_exact=True)
    return meta


def status(*, shadow=False):
    x = shadow_inputs()[0] if shadow else stocks()
    jobs = list(batch_keys(x, SHADOW_DAY if shadow else START))
    segments = [(SHADOW_DAY, SHADOW_DAY)] if shadow else SEGMENTS
    tally = {first: 0 for first, _ in segments}
    totals = tally.copy()
    for code, left, right, _ in jobs:
        bucket = next(a for a, b in segments if a <= left <= right <= b)
        totals[bucket] += 1
        path = source_path(code, left, right)
        if path.is_file() and path.with_suffix(".json").is_file():
            tally[bucket] += 1
    return {
        start: {
            "cached": tally[start],
            "target": totals[start],
            "published": (_archive(start) / "manifest.json").exists(),
        }
        for start in tally
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["build", "verify", "status"])
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--from", dest="first", choices=BOUNDS)
    mode.add_argument(
        "--shadow", action="store_true", help="仅限 2026-12-25 独立的研究观察"
    )
    args = cli.parse_args()
    if args.action == "status":
        print(json.dumps(status(shadow=args.shadow), ensure_ascii=False))
    else:
        if args.action == "build":
            result = (
                build_shadow(progress=True)
                if args.shadow
                else build(args.first or START, progress=True)
            )
        else:
            result = (
                verify_shadow(progress=True)
                if args.shadow
                else verify(args.first, progress=True)
            )
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in [
                        "version",
                        "first",
                        "last",
                        "rows",
                        "valid",
                        "coverage",
                        "reasons",
                        "sha256",
                    ]
                },
                ensure_ascii=False,
            )
        )
