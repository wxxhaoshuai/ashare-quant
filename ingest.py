"""Serial, resumable BaoStock research snapshots. Never reads account credentials."""

import argparse
import hashlib
import json
import os
import signal
import socket
import time
from datetime import date, datetime
from importlib.metadata import version
from pathlib import Path

import baostock as bs
import pandas as pd
from baostock.common.contants import BAOSTOCK_PER_PAGE_COUNT

from probe import SHANGHAI, check_result, members, sessions

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
START, THROUGH = "2014-01-01", "2026-12-11"
FIELDS = "date,code,open,high,low,close,preclose,volume,amount"
STOCK_FIELDS = FIELDS + ",adjustflag,tradestatus,isST"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def checkpoint(path, producer, validate=None):
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        if json.loads(meta.read_text())["sha256"] != sha(path):
            raise ValueError(f"corrupt {path}")
        return False
    df = producer()
    if validate:
        validate(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    df.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(path)
    write_json(
        meta,
        {
            "source": "BaoStock",
            "sdk": version("baostock"),
            "sha256": sha(path),
            "rows": len(df),
            "fields": df.columns.tolist(),
            "retrieved": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        },
    )
    return True


def timeout(*_):
    raise TimeoutError("BaoStock deadline")


def request(call, *args, empty=False, **kwargs):
    for attempt in range(3):
        time.sleep(0.24)
        signal.alarm(120 if call.__name__ == "query_stock_industry" else 60)
        try:
            rs = call(*args, **kwargs)
            check_result(rs)
            rows = []
            while rs.next():
                values = rs.get_row_data()
                if len(values) != len(rs.fields):
                    raise ValueError("wrong field count")
                rows.append(values)
            check_result(rs)
            if (
                call.__name__ in ("query_stock_industry", "query_stock_basic")
                and rows
                and len(rows) % BAOSTOCK_PER_PAGE_COUNT == 0
            ):
                raise ConnectionError(f"suspicious full final page ({len(rows)}); retry")
            if not rows and not empty:
                raise ValueError(f"empty response {args}")
            return pd.DataFrame(rows, columns=rs.fields)
        except Exception as exc:
            signal.alarm(0)
            if attempt == 2:
                raise
            print(f"Retry {call.__name__} {args[:1]}: {exc}", flush=True)
            time.sleep(3 * (attempt + 1))
            signal.alarm(20)
            check_result(bs.login())
        finally:
            signal.alarm(0)


def reference():
    def calendar():
        return pd.concat(
            [
                request(bs.query_trade_dates, a, b)
                for a, b in [
                    (START, "2017-12-31"),
                    ("2018-01-01", "2021-12-31"),
                    ("2022-01-01", "2025-12-31"),
                    ("2026-01-01", "2026-12-31"),
                ]
            ],
            ignore_index=True,
        )

    checkpoint(
        RAW / "calendar.parquet",
        calendar,
        lambda df: sessions(df.to_dict("records"), date.fromisoformat(START), date(2026, 12, 31)),
    )
    print("calendar ok", flush=True)
    for day in [
        "2015-01-05",
        "2015-05-19",
        "2015-05-21",
        "2015-05-25",
        "2015-06-12",
        "2015-12-31",
        "2017-02-13",
        "2017-02-14",
        "2017-02-20",
        "2017-03-01",
        "2021-06-11",
        "2021-06-15",
        "2021-07-19",
        "2026-12-11",
    ] + [f"{year}-{md}" for year in range(2015, 2027) for md in ["03-15", "09-01"]]:
        if day > THROUGH:
            continue
        checkpoint(
            RAW / "vendor" / f"{day}.parquet",
            lambda day=day: request(bs.query_hs300_stocks, date=day),
            lambda df, day=day: members(df.to_dict("records"), day),
        )
    print("membership checkpoints ok", flush=True)
    checkpoint(RAW / "basic.parquet", lambda: request(bs.query_stock_basic))
    fetch_bars("sh.000300", START, THROUGH, index=True)


def fetch_bars(code, start, end, index=False):
    def download():
        segments = []
        for left, right in [(start, min("2019-12-31", end)), (max("2020-01-01", start), end)]:
            if left <= right:
                rows = request(
                    bs.query_history_k_data_plus,
                    code,
                    FIELDS if index else STOCK_FIELDS,
                    left,
                    right,
                    frequency="d",
                    adjustflag="3",
                    empty=True,
                )
                if not rows.empty:
                    segments.append(rows)
        if not segments:
            raise ValueError(f"empty history {code} {start} {end}")
        return pd.concat(segments, ignore_index=True)

    def validate(df):
        if (
            df.date.duplicated().any()
            or not df.date.is_monotonic_increasing
            or not df.code.eq(code).all()
        ):
            raise ValueError(f"invalid keys for {code}")
        if not index and not df.adjustflag.eq("3").all():
            raise ValueError(f"wrong adjustment basis {code}")

    return checkpoint(
        RAW / ("indices" if index else "bars") / f"{code}_{start}_{end}.parquet", download, validate
    )


def run(mode):
    if mode == "reference":
        return reference()
    if mode == "sectors":
        for year in range(2020, 2027):
            for md in ("03-31", "06-30", "09-30", "12-31"):
                dt = f"{year}-{md}"
                if "2020-09-30" <= dt <= THROUGH:

                    def validate(df, dt=dt):
                        if (
                            len(df) < 3500
                            or df.code.duplicated().any()
                            or df.updateDate.nunique() != 1
                            or df.updateDate.max() > dt
                        ):
                            raise ValueError(f"invalid sector date {dt}")

                    checkpoint(
                        RAW / "sectors" / f"{dt}.parquet",
                        lambda dt=dt: request(bs.query_stock_industry, date=dt),
                        validate,
                    )
                    print("sectors", dt, flush=True)
        return
    jobs = json.loads((DATA / f"{mode}_jobs.json").read_text())
    failures = {}
    changed = 0
    for i, job in enumerate(jobs, start=1):
        try:
            if mode == "bars":
                changed += fetch_bars(*job)
            elif mode == "actions":
                code, year = job
                changed += fetch_action(code, year)
            else:
                raise ValueError("unknown mode")
        except Exception as exc:
            failures[str(job)] = repr(exc)
            print("failed", job, exc, flush=True)
            if len(failures) >= 10:
                break
        if i % 25 == 0 or i == len(jobs):
            print(mode, i, "/", len(jobs), "new", changed, "failures", len(failures), flush=True)
    if failures:
        raise SystemExit(str(failures))


def fetch_action(code, year):
    return checkpoint(
        RAW / "actions" / f"{code}_{year}.parquet",
        lambda: request(bs.query_dividend_data, code, str(year), "operate", empty=True),
    )


def connect():
    socket.setdefaulttimeout(55)
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(35)
    check_result(bs.login())
    signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "bars", "actions", "sectors"])
    args = parser.parse_args()
    connect()
    try:
        run(args.mode)
    finally:
        signal.alarm(15)
        bs.logout()
        signal.alarm(0)
