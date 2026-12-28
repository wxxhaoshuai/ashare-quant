"""Plan bounded stock-year caches. A download queue is never a signal universe."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict

import pandas as pd

from ingest import DATA, RAW, THROUGH, write_json
from universe import all_events, anchor, calendar


def plan_bars(holdout=False):
    dates = calendar()
    events = all_events(dates)
    begin, end = ("2025-01-01", THROUGH) if holdout else ("2015-01-01", "2024-12-31")
    earliest = "2025-01-01" if holdout else "2014-05-01"
    windows = defaultdict(list)

    def add(code, a, b):
        if a <= b and b >= begin and a <= end:
            windows[code].extend([max(a, begin), min(b, end)])

    # Include each official name from its first observed episode to its last,
    # plus diagnostic vendor snapshots (only for coverage, never portfolio selection).
    codes = anchor()
    right = THROUGH
    for event in reversed(events):
        for code in codes:
            add(code, event.effective, right)
        codes = codes - set(event.added) | set(event.removed)
        right = dates[bisect_left(dates, event.effective) - 1]
    for code in codes:
        add(code, "2015-01-01", right)
    for file in sorted((RAW / "vendor").glob("*.parquet")):
        if max("2015-03-15", begin) <= file.stem <= end:
            for code in pd.read_parquet(file).code:
                add(code, file.stem, file.stem)
    # Include historical prices needed by the first 2025 signal without opening the holdout.
    if not holdout:
        for event in events:
            if "2025-01-01" <= event.effective <= "2025-08-31":
                for code in event.added:
                    add(code, end, end)
    jobs = []
    for code, span in windows.items():
        start = max(earliest, dates[max(0, bisect_left(dates, min(span)) - 145)])
        stop = min(end, dates[min(len(dates) - 1, bisect_right(dates, max(span)) + 100)])
        jobs.append([code, start, stop])
    sample = set(pd.read_parquet(RAW / "vendor/2021-06-11.parquet").code)
    jobs.sort(
        key=lambda job: (
            job[0] not in {"sh.600000", "sz.000001", "sh.600519", "sh.600036", "sz.300750"},
            job[0] not in sample,
            job[0],
        )
    )
    return jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", action="store_true")
    args = p.parse_args()
    jobs = plan_bars(args.holdout)
    write_json(DATA / "bars_jobs.json", jobs)
    write_json(DATA / ("holdout_bars.json" if args.holdout else "dev_bars.json"), jobs)
    days = calendar()
    print(
        len(jobs),
        "stocks",
        sum(bisect_right(days, j[2]) - bisect_left(days, j[1]) for j in jobs),
        "max rows",
    )
