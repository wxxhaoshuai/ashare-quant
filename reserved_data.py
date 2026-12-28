"""Build a separate post-freeze dataset without editing the historical experiment or its inputs."""

import argparse
import hashlib
import json
from dataclasses import asdict

import pandas as pd

from assemble import (
    checked_bars,
    inspect_dates,
    payouts,
    quarter_dates,
    read_files,
    snapshot_files,
)
from evaluation import LOCK, OUT, check_lock
from features import Market
from ingest import DATA, RAW, ROOT, THROUGH, write_json
from reconcile import checked
from universe import calendar


def build(partial=True):
    frozen = check_lock()
    if (OUT / "reserved-started.json").is_file():
        checked(partial, "submitted holdout data cannot be republished")
    plan = json.loads((DATA / "holdout_bars.json").read_bytes())
    files = [RAW / "bars" / f"{c}_{a}_{b}.parquet" for c, a, b in plan]
    received = [f for f in files if f.with_suffix(".json").is_file()]
    issues = []
    if len(received) != len(plan):
        issues.append(dict(kind="pending", count=len(plan) - len(received)))
    bars = checked_bars(read_files(received))
    delist = pd.read_parquet(RAW / "basic.parquet").set_index("code").outDate
    marker = bars.date.eq(bars.code.map(delist)) & ~bars.tradestatus & bars.volume.eq(0)
    bars = bars[~marker].copy()
    days = calendar()
    sessions = [d for d in days if "2025-01-01" <= d <= THROUGH]
    count, missing = inspect_dates(bars, plan, sessions, THROUGH, issues)
    dev = DATA / "dev"
    warmup = pd.read_parquet(dev / "bars.parquet", filters=[("date", ">=", "2024-04-01")])
    names = set(bars.code)
    prior = warmup.loc[(warmup.date == "2024-12-31") & warmup.code.isin(names)].copy()
    # Only compare adjacent input sessions. A retired and re-admitted member may have a
    # multi-year gap between two distinct windows. No company action is inferred across it.
    starts = bars.groupby("code").date.min()
    adjacent = prior[prior.code.isin(starts[starts == sessions[0]].index)]
    aligned = pd.concat([adjacent, bars], ignore_index=True).sort_values(["code", "date"])
    actions, sources, divinfo = payouts(
        aligned, days, json.loads((ROOT / "reserved_adjustments.json").read_bytes()), issues
    )
    if count != len(sessions) * 300:
        issues.append(dict(kind="incomplete_member_days", actual=count, expected=len(sessions) * 300))
    summary = dict(
        symbols=int(bars.code.nunique()),
        rows=len(bars),
        sessions=len(sessions),
        member_days=count,
        member_gaps=missing,
        distributions=divinfo,
        suspensions=int((~bars.tradestatus).sum()),
        risk_warnings=int(bars.isST.sum()),
        delisting_markers_removed=int(marker.sum()),
        issues=issues,
        partial=partial,
    )
    print({**summary, "issues": len(issues)})
    if not (OUT / "reserved-started.json").is_file():
        write_json(DATA / "reserved_review.json", summary)
    if partial:
        return summary
    checked(not issues, "unresolved issues in data/reserved_review.json")
    conversions = json.loads((ROOT / "conversions.json").read_bytes())
    expected = delist[delist.index.isin(names) & delist.between(sessions[0], THROUGH)].to_dict()
    checked({e["old"]: e["effective"] for e in conversions} == expected, "unmapped delisting")
    checked(len({e["effective"] for e in conversions}) == len(conversions), "simultaneous mergers")
    for e in conversions:
        checked(
            e["tradeable"] in sessions
            and e["effective"] in sessions
            and e["effective"] <= e["tradeable"]
            and e["new"] in names
            and float(e["ratio"]) > 0
            and len(e["sources"]) >= 2,
            "incomplete corporate conversion",
        )
        stand_in = bars.loc[bars.code.eq(e["new"]) & bars.date.between(e["effective"], e["tradeable"])]
        checked(
            len(stand_in) == sessions.index(e["tradeable"]) - sessions.index(e["effective"]) + 1,
            "conversion price gap",
        )
    checked(Market().manifest["snapshot"] == frozen["snapshot"], "development snapshot mismatch")
    inputs = (
        received
        + list(sources)
        + [
            dev / "manifest.json",
            dev / "bars.parquet",
            RAW / "calendar.parquet",
            RAW / "basic.parquet",
            DATA / "holdout_bars.json",
            DATA / "universe.json",
            DATA / "benchmarks_all.parquet",
            DATA / "benchmarks_all_checks.json",
            ROOT / "reserved_adjustments.json",
            ROOT / "conversions.json",
            LOCK,
        ]
    )
    inputs.extend([RAW / "sectors" / f"{d}.parquet" for d in quarter_dates(True)])
    inputs.extend(
        f
        for f in (RAW / "indices").glob("*.json")
        if f.name.startswith(("000300-", "H00300-", "H00984-"))
    )
    digests = snapshot_files(inputs)
    version = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    target = DATA / "all"
    target.mkdir(exist_ok=True)
    combined = pd.concat([warmup[warmup.code.isin(names)], bars], ignore_index=True).sort_values(
        ["code", "date"]
    )
    checked(not combined.duplicated(["code", "date"]).any(), "overlapping holdout histories")
    combined.to_parquet(target / "bars.parquet", compression="zstd", index=False)
    write_json(
        target / "actions.json",
        [{k: str(v) for k, v in asdict(e).items()} for e in actions.values() if e.ex >= "2025-01-01"],
    )
    outputs = snapshot_files([target / "bars.parquet", target / "actions.json"])
    write_json(
        target / "manifest.json",
        dict(summary=summary, snapshot=version, inputs=digests, outputs=outputs),
    )
    return version


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", action="store_true")
    build(not p.parse_args().publish)
