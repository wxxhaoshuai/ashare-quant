"""Read-only historical five-minute diagnostics. No factors, returns or repairs.

Annual groups use the signal date, including the 2021-12-31 and 2026-12-11
endpoints of the source library. They are not counts of executable weeks.
"""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from alpha import minute_factors as mf
from alpha import minute_source as source
from alpha.minute_source import require
from p0 import PLAN, ROOT, minutes


def _read(raw, columns=None):
    return pq.ParquetFile(pa.BufferReader(raw)).read(columns=columns, use_threads=False)


def _daily(audit, prior):
    # The two daily archives overlap. Partition the requested keys before joining.
    parts = []
    for segment in ("dev", "all"):
        keys = audit.loc[audit["sample"].eq("dev") == (segment == "dev"), minutes.KEYS]
        if keys.empty:
            continue
        path = f"data/{segment}/bars.parquet"
        table = _read(
            minutes._verified(ROOT / path, prior[path]),
            ["date", "code", "tradestatus", "open_active", *mf.COLUMNS],
        )
        selected = table.filter(
            pc.is_in(table["date"], value_set=pa.array(keys.signal.unique()))
        )
        frame = selected.to_pandas(use_threads=False).rename(columns={"date": "signal"})
        parts.append(
            keys.merge(frame, on=minutes.KEYS, how="left", validate="one_to_one")
        )
    daily = (
        pd.concat(parts)
        .set_index(minutes.KEYS)
        .reindex(pd.MultiIndex.from_frame(audit[minutes.KEYS]))
    )
    values = daily[mf.COLUMNS].to_numpy(dtype=float)
    require(
        daily[["tradestatus", "open_active"]].eq(True).all(axis=None)
        and np.isfinite(values).all()
        and (values > 0).all(),
        "日线缺失、停牌或价量异常",
    )
    return values


def _replay():
    """Check all original inputs against the frozen minute manifest, including rejections."""
    directory = source.BASE / "library" / source.START
    manifest = json.loads(
        minutes._verified(directory / "manifest.json", minutes.MANIFEST_SHA[False])
    )
    summary = manifest["summary"]
    audit = _read(
        minutes._verified(directory / "table.parquet", summary["sha256"])
    ).to_pandas(use_threads=False)
    ok = audit.reason.eq("ok")
    require(
        not audit.duplicated(minutes.KEYS).any()
        and audit.rows.eq(mf.N).all()
        and audit.loc[~ok, list(mf.FACTORS)].isna().all(axis=None)
        and not audit.loc[~ok, "strict"].any(),
        "历史分钟键、根数或隔离状态异常",
    )
    daily = _daily(audit, summary["prior"])
    files = {item["file"]: item for item in manifest["inputs"]}
    indices = {
        (d, c): i
        for i, (d, c) in enumerate(
            audit[minutes.KEYS].itertuples(index=False, name=None)
        )
    }
    archived = {k: audit[k].to_numpy() for k in audit}
    for code, left, right, days in source.batch_keys(audit):
        path = source.source_path(code, left, right)
        item = files.pop(path.relative_to(source.BASE).as_posix())
        bars = _read(minutes._verified(path, item["sha256"]))
        require(len(bars) == item["rows"], "分钟原件行数不符")
        bars = bars.filter(pc.is_in(bars["date"], value_set=pa.array(days)))
        require(
            bars["date"].to_pylist() == [d for d in days for _ in mf.ENDS]
            and bars["time"].to_pylist()
            == [d.replace("-", "") + t for d in days for t in mf.ENDS]
            and bars["code"].to_pylist() == [code] * len(bars)
            and bars["adjustflag"].to_pylist() == ["3"] * len(bars),
            f"分钟原件日期、时刻、代码或复权标志不符 {code}",
        )
        ids = [indices.pop((d, code)) for d in days]
        values = np.column_stack(
            [bars[k].cast(pa.float64()).to_numpy() for k in mf.COLUMNS]
        )
        reason, stats = mf.validate(
            values.reshape(len(days), mf.N, -1),
            daily[ids],
            np.ones(len(days), dtype=bool),
        )
        require(np.array_equal(reason, archived["reason"][ids]), f"隔离原因不符 {code}")
        for k, v in stats.items():
            require(
                np.array_equal(v, archived[k][ids]), f"原件与日线差额不符 {code} {k}"
            )
    require(not files and not indices, "历史分钟原件或信号未核完")
    return audit.assign(open_fen=daily[:, 0], volume=daily[:, 4], amount=daily[:, 5])


def _streak(sz):
    medians = sz.groupby("signal")[["volume_fraction", "amount_fraction"]].median()
    high = medians.gt(mf.TOLERANCE).all(axis=1)
    runs = high.groupby(high.ne(high.shift()).cumsum())
    longest = max((g for _, g in runs if g.iloc[0]), key=len, default=None)
    if longest is None:
        return None
    return {
        "first": str(longest.index[0]),
        "last": str(longest.index[-1]),
        "weeks": len(longest),
    }


def _summarize(x, minimum):
    # First failure is exclusive. Independent volume and amount checks can overlap.
    v, a = x.volume_delta, x.amount_delta
    vol = np.maximum(50, x.volume * mf.TOLERANCE)
    amt = np.maximum(50, x.amount * mf.TOLERANCE)
    first = x.reason.eq("daily_volume")
    excess = first & v.gt(vol) & a.gt(amt)
    # Compare implied price of the excess with the daily open. One fen is
    # descriptive only. Rounding and multiple discrepant trades remain possible.
    z = x.assign(
        year=x.signal.str[:4],
        market=x.code.str[:2],
        accepted=x.reason.eq("ok"),
        both_over=v.abs().gt(vol) & a.abs().gt(amt),
        open_equal=x.auction_delta_fen.eq(0),
        first_volume_both_positive=excess,
        excess_over_4800=excess & v.gt(mf.N * 100),
        excess_away_from_open=excess & (a * 100 - v * x.open_fen).abs().gt(v),
    )
    keys = ["year", "market"]
    grouped = z.groupby(keys)
    annual = grouped.agg(
        weeks=("signal", "nunique"),
        rows=("code", "size"),
        valid=("accepted", "sum"),
        strict=("strict", "sum"),
        open_equal=("open_equal", "sum"),
        volume_fraction_median=("volume_fraction", "median"),
        amount_fraction_median=("amount_fraction", "median"),
        both_over=("both_over", "sum"),
        first_volume_both_positive=("first_volume_both_positive", "sum"),
        excess_over_4800=("excess_over_4800", "sum"),
        excess_away_from_open=("excess_away_from_open", "sum"),
    )
    reasons = (
        grouped.reason.value_counts()
        .unstack(fill_value=0)
        .drop(columns="ok", errors="ignore")
    )
    annual = annual.join(reasons).reset_index()
    sz = z.market.eq("sz")
    # Even a single rejection class puts an upper bound on coverage for the entire pool.
    weekly = (
        z.assign(sz_volume=sz & first)
        .groupby("signal")
        .agg(
            pool=("code", "size"),
            valid=("accepted", "sum"),
            excluded=("sz_volume", "sum"),
        )
    )
    focus = weekly.loc[weekly.index.str.startswith("2024-")]
    require(not focus.empty, "缺少 2024 年信号日")
    rate = focus.valid / focus.pool
    ceiling = (focus.pool - focus.excluded) / focus.pool
    return annual, {
        "rows": len(z),
        "bars": int(z.rows.sum()),
        "weeks": len(weekly),
        "valid": int(z.accepted.sum()),
        "rejected": int((~z.accepted).sum()),
        "sz_longest_both_medians_above_tolerance": _streak(z[sz]),
        "focus_2024": {
            "weeks": len(focus),
            "minimum_coverage": float(minimum),
            "weeks_covered": int(rate.ge(minimum).sum()),
            "lowest_signal": str(rate.idxmin()),
            "min_coverage": float(rate.min()),
            "max_coverage": float(rate.max()),
            "weeks_blocked_by_sz_volume_alone": int(ceiling.lt(minimum).sum()),
            "max_coverage_ceiling_sz_volume": float(ceiling.max()),
        },
    }


def analyze():
    """Return an annual market breakdown and a JSON-safe summary, without writing files."""
    return _summarize(
        _replay(), json.loads(PLAN.read_bytes())["mixing"]["minimum_coverage"]
    )


if __name__ == "__main__":
    table, summary = analyze()
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2, allow_nan=False))
