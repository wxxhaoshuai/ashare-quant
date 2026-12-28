"""Build and audit an immutable input set. A partial check never publishes a research panel."""

import argparse
import hashlib
import json
from bisect import bisect_left, bisect_right
from dataclasses import asdict

import duckdb
import numpy as np
import pandas as pd

from corporate import apply_corrections, normalize
from ingest import DATA, RAW, ROOT, THROUGH, sha, write_json
from reconcile import checked
from universe import Universe, blocked, calendar


def read_files(paths):
    if not paths:
        return pd.DataFrame()
    with duckdb.connect(":memory:") as con:
        return con.read_parquet([str(p) for p in sorted(set(paths))]).df()


def quarter_dates(holdout=False):
    return [
        f"{y}-{m}"
        for y in range(2020, 2027)
        for m in ("03-31", "06-30", "09-30", "12-31")
        if "2020-09-30" <= f"{y}-{m}" <= (THROUGH if holdout else "2024-12-31")
    ]


def checked_bars(df):
    checked(
        len(df) > 0 and not df.duplicated(["code", "date"]).any(), "duplicate or missing market records"
    )
    checked(
        df.adjustflag.eq("3").all()
        and df.isST.isin(["0", "1"]).all()
        and df.tradestatus.isin(["0", "1"]).all(),
        "unclassified quote or wrong adjustment basis",
    )
    active = df.tradestatus.eq("1")
    df = df.drop(columns="adjustflag")
    df["isST"] = df.isST.eq("1")
    df["tradestatus"] = active
    for k in ["open", "high", "low", "close", "preclose"]:
        v = pd.to_numeric(df[k], errors="coerce") * 100
        bad = ~np.isfinite(v) | (v <= 0) | ((v - v.round()).abs() > 1.0e-6)
        if bad.any():
            raise ValueError(f"invalid {k} in fen: {df.loc[bad, ['date', 'code', k]].head().values}")
        df[k] = v.round().astype("int32")
    for k in ["volume", "amount"]:
        vals = pd.to_numeric(df[k].mask(~active & df[k].eq(""), "0"), errors="coerce")
        bad = ~np.isfinite(vals) | (vals < 0) | (active & (vals == 0))
        if bad.any():
            raise ValueError(f"bad {k}: {df.loc[bad, ['date', 'code', k]].head().values}")
        df[k] = vals.astype("float64")
    bad = (df.high < df[["open", "close"]].max(axis=1)) | (df.low > df[["open", "close"]].min(axis=1))
    if bad.any():
        raise ValueError(f"bad OHLC {df[bad].head()}")
    # The issuer confirmed an afternoon halt. Morning trades and close-of-day status both stand.
    # https://epaper.stcn.com/con/202306/26/content_2498558.html
    afternoon = df.code.eq("sh.688065") & df.date.eq("2023-06-15")
    unusual = ~active & df.volume.gt(0) & ~afternoon
    checked(
        not unusual.any(),
        f"unresolved partial suspension {df.loc[unusual, ['code', 'date']].head().values}",
    )
    df["open_active"] = active | (afternoon & df.volume.gt(0))
    return df.sort_values(["code", "date"], ignore_index=True)


def snapshot_files(files):
    info = {}
    for f in sorted(set(files)):
        digest = sha(f)
        if f.suffix == ".parquet" and RAW in f.parents:
            meta = json.loads(f.with_suffix(".json").read_bytes())
            checked(digest == meta["sha256"], f"input checksum failure {f}")
        info[str(f.relative_to(ROOT))] = digest
    return info


def inspect_dates(df, jobs, days, last, issues):
    basics = pd.read_parquet(RAW / "basic.parquet").set_index("code")
    windows = {}
    for code, a, b in jobs:
        windows.setdefault(code, []).append((a, b))
    allowed = set(days)
    checked(not (set(df.date) - allowed), "quotes outside calendar")
    first = {}
    for code, group in df.groupby("code"):
        ipo = basics.at[code, "ipoDate"]
        removed = basics.at[code, "outDate"] or "9999-12-31"
        expected = set()
        for start, stop in windows[code]:
            expected.update(
                days[
                    bisect_left(days, max(start, ipo)) : min(
                        bisect_left(days, removed), bisect_right(days, stop)
                    )
                ]
            )
        missing = sorted(expected - set(group.date))
        extra = sorted(set(group.date) - expected)
        if missing or extra:
            issues.append(
                dict(
                    kind="window",
                    code=code,
                    n_missing=len(missing),
                    missing=missing[:5],
                    n_extra=len(extra),
                    extra=extra[:5],
                )
            )
        first[code] = min(group.date)
    u = Universe()
    available = set(first)
    positions = {d: i for i, d in enumerate(days)}
    coverage = np.zeros((len(days), len(available)), dtype=bool)
    columns = {c: k for k, c in enumerate(sorted(available))}
    coverage[df.date.map(positions).values, df.code.map(columns).values] = True
    holes = {}
    total = 0
    for d in days:
        if not "2015-03-16" <= d <= last or blocked(d):
            continue
        rec = u.records[bisect_right(u.dates, d) - 1]
        if d <= rec["known"]:
            continue
        for c in rec["codes"]:
            if c not in available:
                continue
            total += 1
            if not coverage[positions[d], columns[c]]:
                holes.setdefault(c, []).append(d)
    for c, gaps in holes.items():
        issues.append(
            dict(kind="missing_member", code=c, first=gaps[0], last=gaps[-1], count=len(gaps))
        )
    return total, sum(len(v) for v in holes.values())


def payouts(df, days, rules, issues):
    previous = df.groupby("code", sort=False).close.shift()
    gap = df.loc[
        (df.date >= "2021-01-01") & previous.notna() & df.preclose.ne(previous),
        ["code", "date", "preclose"],
    ].copy()
    gap["prior"] = previous.loc[gap.index].astype(int)
    pairs = set(zip(gap.code, gap.date, strict=True))
    files = {RAW / "actions" / f"{c}_{d[:4]}.parquet" for c, d in pairs}
    missing = {p for p in files if not p.with_suffix(".json").exists()}
    if missing:
        issues.append(
            dict(
                kind="missing_issuer_year",
                count=len(missing),
                first=sorted(p.name for p in missing)[:5],
            )
        )
    source = read_files(files - missing)
    raw = source.to_dict("records")
    updated, rights, used = apply_corrections(raw, rules, days, pairs)
    groups = {}
    for row in updated:
        groups.setdefault((row["code"], row["dividOperateDate"]), []).append(row)
    events = {}
    previous_day = dict(zip(days[1:], days[:-1], strict=True))
    for key, items in groups.items():
        try:
            (act,) = normalize(items)
            if previous_day[act.ex] != act.register:
                raise ValueError(f"non-adjacent record {act.code} {act.ex} {act.register}")
            events[key] = act
        except Exception as exc:
            issues.append(dict(kind="distribution_conflict", key=key, error=str(exc)))
    for c, d, p, prior in gap.itertuples(index=False, name=None):
        key = c, d
        if key in rights or RAW / "actions" / f"{c}_{d[:4]}.parquet" in missing:
            continue
        if key not in events:
            issues.append(dict(kind="unexplained_reference", code=c, day=d, difference=prior - p))
            continue
        ev = events[key]
        residual = round(float(p * (1 + ev.gift + ev.split) + 100 * ev.cash - prior), 4)
        # Allow small reference differences due to price tick and non-participating treasury shares.
        if abs(residual) > 1.5 and key not in used:
            issues.append(
                dict(kind="reference_review", code=c, day=d, cash=str(ev.cash), error_fen=residual)
            )
    info = dict(
        issuer_year_files=len(files - missing),
        source_rows=len(raw),
        events=len(events),
        reference_changes=len(gap),
        rights_not_taken=len(rights),
        reviewed=len(used),
        duplicate_or_different_share_classes=len(updated) - len(groups),
    )
    return events, files - missing, info


def assemble(holdout=False, partial=False):
    tag = "all" if holdout else "dev"
    last = THROUGH if holdout else "2024-12-31"
    days = calendar()
    issues = []
    jobs = json.loads((DATA / "dev_bars.json").read_bytes())
    if holdout:
        jobs += json.loads((DATA / "holdout_bars.json").read_bytes())
    files = [RAW / "bars" / f"{code}_{a}_{b}.parquet" for code, a, b in jobs]
    present = [p for p in files if p.with_suffix(".json").exists()]
    if len(files) != len(present):
        issues.append(dict(kind="missing_bars", count=len(files) - len(present)))
    market = checked_bars(read_files(present))
    # Some securities carry one empty suspension marker on their delisting date.
    delist = pd.read_parquet(RAW / "basic.parquet").set_index("code").outDate
    markers = market.date.eq(market.code.map(delist)) & ~market.tradestatus & market.volume.eq(0)
    market = market.loc[~markers].copy()
    member_days, holes = inspect_dates(market, jobs, days, last, issues)
    actions, sources, divinfo = payouts(
        market, days, json.loads((ROOT / "adjustments.json").read_bytes()), issues
    )
    sectors = [RAW / "sectors" / f"{d}.parquet" for d in quarter_dates(holdout)]
    missing = [p.stem for p in sectors if not p.with_suffix(".json").exists()]
    if missing:
        issues.append(dict(kind="missing_industries", dates=missing))
    summary = dict(
        rows=len(market),
        symbols=market.code.nunique(),
        suspensions=int((~market.tradestatus).sum()),
        afternoon_halts=int((market.open_active & ~market.tradestatus).sum()),
        risk_warnings=int(market.isST.sum()),
        member_days=member_days,
        member_gaps=holes,
        delisting_markers_removed=int(markers.sum()),
        distributions=divinfo,
        issues=issues,
        partial=partial,
    )
    print(json.dumps({**summary, "issues": len(issues)}, ensure_ascii=False))
    if partial or issues:
        write_json(DATA / f"{tag}_review.json", summary)
        if issues and not partial:
            raise SystemExit(f"Stopped: review {tag}_review.json")
        return summary
    benchmark = "benchmarks_all" if holdout else "benchmarks"
    inputs = (
        present
        + list(sources)
        + sectors
        + [
            RAW / "calendar.parquet",
            RAW / "basic.parquet",
            DATA / "checks.json",
            DATA / "universe.json",
            DATA / f"{benchmark}.parquet",
            DATA / f"{benchmark}_checks.json",
            ROOT / "adjustments.json",
            DATA / "dev_bars.json",
        ]
        + list((RAW / "vendor").glob("*.parquet"))
    )
    if holdout:
        inputs.append(DATA / "holdout_bars.json")
    inputs.extend(f for f in (DATA / "announcements").iterdir() if not f.stem.startswith("index"))
    inputs.extend((RAW / "indices").glob("*.parquet"))
    inputs.extend(
        f
        for f in (RAW / "indices").glob("*.json")
        if f.name.startswith(("000300-", "H00300-", "H00984-")) and f.stem[-4:] <= last[:4]
    )
    checksums = snapshot_files(inputs)
    version = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    target = DATA / tag
    target.mkdir(exist_ok=True)
    market.to_parquet(target / "bars.parquet", compression="zstd", index=False)
    write_json(
        target / "actions.json", [{k: str(v) for k, v in asdict(a).items()} for a in actions.values()]
    )
    outputs = snapshot_files([target / "bars.parquet", target / "actions.json"])
    write_json(
        target / "manifest.json",
        dict(summary=summary, snapshot=version, inputs=checksums, outputs=outputs),
    )
    print(tag, version)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", action="store_true")
    p.add_argument(
        "--partial", action="store_true", help="diagnostics only; do not publish any dataset"
    )
    a = p.parse_args()
    assemble(a.holdout, a.partial)
