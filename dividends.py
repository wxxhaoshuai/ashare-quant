"""Queue only the issuer-years showing an ex-rights reference price change.

The workflow additionally screens all held sessions for unexplained gaps and
aborts on unhandled events. No backfill of missing cash with a price return.
"""

import argparse
import json
import signal
import time

import baostock as bs
import pandas as pd

from ingest import DATA, RAW, connect, fetch_action, write_json


def detect(path, start):
    df = pd.read_parquet(path, columns=["date", "preclose", "close"])
    current = pd.to_numeric(df.preclose, errors="coerce")
    previous = pd.to_numeric(df.close, errors="coerce").shift()
    gaps = (current - previous).abs() > 0.00011
    return set(df.date[gaps & df.date.ge(start)].str[:4])


def phase_queue(phase, wait):
    # Reference-year sample is retained for the independent ledger regression.
    if phase == "dev":
        yield ("sh.600000", "2019")
    pending = json.loads((DATA / f"{phase}_bars.json").read_text())
    start = "2021-01-01" if phase == "dev" else "2025-01-01"
    deadline = time.monotonic() + wait * 60
    while pending:
        todo = []
        for code, a, b in pending:
            file = RAW / "bars" / f"{code}_{a}_{b}.parquet"
            if not file.with_suffix(".json").exists():
                todo.append([code, a, b])
                continue
            for year in sorted(detect(file, start)):
                yield code, year
        if not todo or time.monotonic() >= deadline:
            if todo:
                print("bars pending", len(todo))
            return
        pending = todo
        time.sleep(10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["dev", "holdout"])
    p.add_argument("--wait-min", type=float, default=0)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    all_jobs = []
    failures = []
    active = False
    try:
        for job in phase_queue(args.phase, args.wait_min):
            if job in all_jobs:
                continue
            all_jobs.append(job)
            if args.fetch:
                if not active:
                    connect()
                    active = True
                try:
                    fetch_action(*job)
                except Exception as exc:
                    print("failed", job, exc, flush=True)
                    failures.append(job)
                    if len(failures) >= 10:
                        raise
            if len(all_jobs) % 50 == 0:
                print("issuer-years", len(all_jobs), job, "failed", len(failures), flush=True)
    finally:
        if active:
            signal.alarm(15)
            bs.logout()
            signal.alarm(0)
    write_json(DATA / f"{args.phase}_actions.json", sorted(all_jobs))
    print("issuer-years", len(all_jobs))
    if failures:
        raise SystemExit(str(failures))


if __name__ == "__main__":
    main()
