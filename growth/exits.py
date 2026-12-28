"""Extend exit-only marks after a suspension or a run of rejected liquidation orders."""

import argparse
import json
import signal

import pandas as pd

from assemble import checked_bars
from growth import CACHE, LAST
from growth.collect import checked_file, gaps
from ingest import DATA, STOCK_FIELDS, bs, checkpoint, connect, request
from reconcile import checked
from universe import calendar

# These two names could be bought before suspension and had zero eligible
# weekly exit opens between their last buy signal and the end of v1's data.
EXTRA = (
    ("sh.600666", "2017-11-07", "2018-09-28"),
    ("sh.601118", "2018-11-08", "2019-04-30"),
    # Membership ended earlier, but frozen sell orders exceeded the prior ADV cap.
    ("sh.600177", "2021-11-15", LAST),
)


def exit_file(code):
    return CACHE / "exits" / f"{code}.parquet"


def extensions(fetch=False):
    rows = []
    days = calendar()
    base = json.loads((DATA / "dev_bars.json").read_bytes())
    for code, a, b in EXTRA:
        checked(a <= b <= LAST, "supplement beyond development dates")
        f = exit_file(code)
        if fetch:
            checkpoint(
                f,
                lambda code=code, a=a, b=b: request(
                    bs.query_history_k_data_plus,
                    code,
                    STOCK_FIELDS,
                    a,
                    b,
                    frequency="d",
                    adjustflag="3",
                ),
            )
        old_end = next(end for name, _, end in base if name == code)
        checked(
            days[days.index(a) - 1] == max(d for d in days if d <= old_end),
            f"overlapping or missing exit history for {code}",
        )
        q = checked_bars(pd.read_parquet(checked_file(f)))
        checked(
            q.code.eq(code).all()
            and q.date.tolist() == [d for d in days if a <= d <= b]
            and q.tradestatus.sum() >= 30,
            f"incomplete exit marks {code}",
        )
        rows.append(q)
    return pd.concat(rows, ignore_index=True)


def exit_events(ext):
    base = pd.read_parquet(DATA / "dev/bars.parquet", filters=[("code", "in", [c for c, *_ in EXTRA])])
    prev = base.sort_values(["code", "date"]).groupby("code").tail(1)
    return gaps(pd.concat([prev, ext], ignore_index=True).sort_values(["code", "date"]), LAST)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch", action="store_true")
    online = cli.parse_args().fetch
    if online:
        connect()
    try:
        f = extensions(online)
        print(f.loc[f.tradestatus].groupby("code").date.agg(["min", "max", "count"]))
        g = exit_events(f)
        print(g)
        for c, year in sorted({(r.code, r.date[:4]) for r in g.itertuples()}):
            p = CACHE / "exits" / f"{c}_{year}.parquet"
            if online:
                checkpoint(
                    p,
                    lambda c=c, year=year: request(
                        bs.query_dividend_data, c, year, "operate", empty=True
                    ),
                )
            checked_file(p)
    finally:
        if online:
            signal.alarm(15)
            bs.logout()
            signal.alarm(0)
