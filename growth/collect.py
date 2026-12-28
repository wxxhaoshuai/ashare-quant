"""Small, idempotent downloads. Use separate files so v1 remains reproducible."""

import argparse
import json
import signal
from pathlib import Path

import pandas as pd

from growth import CACHE, FIRST, LAST
from ingest import DATA, RAW, bs, checkpoint, connect, request, sha

EXTRA = "date,code,close,turn,peTTM,pbMRQ,psTTM,pcfNcfTTM,tradestatus,adjustflag"


def gaps(frame, through="2020-12-31"):
    prior = frame.groupby("code", sort=False).close.shift()
    z = frame.loc[
        frame.date.between(FIRST, through) & prior.notna() & frame.preclose.ne(prior),
        ["code", "date", "preclose"],
    ].copy()
    z["prior"] = prior.loc[z.index].astype(int)
    return z


def jobs(mode):
    if mode == "values":
        rows = json.loads((DATA / "dev_bars.json").read_bytes())
        if any(a > b or b > LAST for _, a, b in rows) or len(set(c for c, *_ in rows)) != len(rows):
            raise ValueError("unrecognized development quotes")
        return rows
    if mode == "sectors":
        return [(d.strftime("%Y-%m-%d"),) for d in pd.date_range("2016-09-30", "2020-06-30", freq="QE")]
    if mode == "actions":
        frame = pd.read_parquet(
            DATA / "dev/bars.parquet", columns=["code", "date", "close", "preclose"]
        )
        z = gaps(frame)
        return sorted({(r.code, r.date[:4]) for r in z.itertuples()})
    raise ValueError(mode)


def path(mode, job):
    name = "_".join(job) + ".parquet"
    if mode == "actions" and (RAW / mode / Path(name).with_suffix(".json")).is_file():
        return RAW / mode / name
    return CACHE / mode / name


def checked_file(p):
    meta = json.loads(p.with_suffix(".json").read_bytes())
    if sha(p) != meta["sha256"]:
        raise ValueError(f"corrupt input {p.name}")
    return p


def get_one(mode, job):
    p = path(mode, job)
    if RAW in p.parents:
        checked_file(p)
        return False
    if mode == "sectors":
        (dt,) = job

        def check(f):
            if (
                len(f) < 2600
                or f.code.duplicated().any()
                or f.updateDate.nunique() != 1
                or not "" < f.updateDate.max() <= dt
            ):
                raise ValueError(f"invalid sector date {dt}")

        return checkpoint(p, lambda: request(bs.query_stock_industry, date=dt), check)
    if mode == "actions":
        code, year = job
        return checkpoint(p, lambda: request(bs.query_dividend_data, code, year, "operate", empty=True))
    code, start, end = job

    def fetch():
        parts = []
        for left, right in [(start, min(end, "2019-12-31")), (max(start, "2020-01-01"), end)]:
            if left <= right:
                f = request(
                    bs.query_history_k_data_plus,
                    code,
                    EXTRA,
                    left,
                    right,
                    frequency="d",
                    adjustflag="3",
                    empty=True,
                )
                if len(f):
                    parts.append(f)
        if not parts:
            raise ValueError(f"no prices {code}")
        return pd.concat(parts, ignore_index=True)

    def check(f):
        if (
            f.date.duplicated().any()
            or not f.date.is_monotonic_increasing
            or not f.date.between(start, end).all()
            or not f.code.eq(code).all()
            or not f.adjustflag.eq("3").all()
            or list(f.columns) != EXTRA.split(",")
        ):
            raise ValueError(f"bad keys {code}")

    return checkpoint(p, fetch, check)


def run(mode):
    queue = jobs(mode)
    failures, changed = [], 0
    print(mode, "jobs", len(queue), flush=True)
    for i, job in enumerate(queue, start=1):
        try:
            changed += get_one(mode, job)
        except Exception as exc:
            failures.append((job, repr(exc)))
            print("failed", job, exc, flush=True)
            if len(failures) >= 8:
                break
        if i % 25 == 0 or mode == "sectors" or i == len(queue):
            print(mode, i, "/", len(queue), "new", changed, "failed", len(failures), flush=True)
    return failures


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("modes", nargs="+", choices=["sectors", "actions", "values"])
    args = arg.parse_args()
    connect()
    try:
        errors = []
        for mode in args.modes:
            errors.extend(run(mode))
        if errors:
            raise SystemExit(str(errors))
    finally:
        signal.alarm(15)
        bs.logout()
        signal.alarm(0)
