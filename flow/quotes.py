"""Fetch only the missing public turnover and valuation observations, without login secrets."""

import argparse
import signal

import pandas as pd

from flow import CACHE
from growth.collect import EXTRA, checked_file
from growth.design import load
from growth.inputs import check_values
from ingest import DATA, RAW, ROOT, bs, checkpoint, connect, request, sha, write_json
from reconcile import checked

RECEIPT = CACHE / "quotes.json"
VALUES = CACHE / "values.parquet"


def validate(f, code, first, last):
    checked(
        not f.empty
        and list(f.columns) == EXTRA.split(",")
        and f.code.eq(code).all()
        and f.date.is_unique
        and f.date.is_monotonic_increasing
        and f.date.between(first, last).all()
        and f.adjustflag.eq("3").all(),
        f"异常的行情或日期 {code}",
    )


def single(code, first, last):
    path = CACHE / "quotes" / f"{code}_{first}_{last}.parquet"

    def fetch():
        return request(
            bs.query_history_k_data_plus,
            code,
            EXTRA,
            first,
            last,
            frequency="d",
            adjustflag="3",
        )

    if not path.is_file():
        checkpoint(path, fetch, lambda f: validate(f, code, first, last))
    return checked_file(path)


def run(fetch=False):
    jobs = load(DATA / "holdout_bars.json")
    checked(len(jobs) == len({r[0] for r in jobs}) == 339, "股票清单变更")
    if fetch:
        connect()
    paths = []
    try:
        for n, job in enumerate(jobs, 1):
            if not fetch:
                path = CACHE / "quotes" / ("_".join(job) + ".parquet")
                paths.append(checked_file(path))
            else:
                paths.append(single(*job))
            if n % 25 == 0 or n in (1, len(jobs)):
                print("补充换手和估值", n, "/", len(jobs), flush=True)
    finally:
        if fetch:
            signal.alarm(15)
            bs.logout()
            signal.alarm(0)
    expected = pd.read_parquet(
        DATA / "all/bars.parquet", filters=[("date", ">=", "2025-01-01")]
    )
    outdates = pd.read_parquet(RAW / "basic.parquet").set_index("code").outDate
    vals, info = check_values(
        pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True),
        expected,
        outdates,
    )
    checked(
        len(vals) == len(expected)
        and vals.date.min() >= "2025-01-01"
        and vals.date.max() == "2026-12-11",
        "quote span",
    )
    files = {
        str(p.relative_to(ROOT)): sha(p)
        for p in paths
        + [DATA / "all/bars.parquet", DATA / "holdout_bars.json", RAW / "basic.parquet"]
    }
    if RECEIPT.is_file():
        pd.testing.assert_frame_equal(pd.read_parquet(VALUES), vals, check_exact=True)
    else:
        vals.to_parquet(VALUES, index=False, compression="zstd")
    meta = {"inputs": files, "values": sha(VALUES), "summary": info}
    if RECEIPT.is_file():
        checked(load(RECEIPT) == meta, "输入版本不同")
    else:
        write_json(RECEIPT, meta)
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    run(parser.parse_args().fetch)
