"""Read CSI official price and total return histories into a development-only directory."""

import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

from benchmarks import URL
from growth import CACHE, LAST
from ingest import DATA, RAW, sha, write_json
from reconcile import checked
from universe import calendar


def historical(code, year, online):
    p = CACHE / "indices" / f"{code}-{year}.json"
    if not p.is_file():
        if not online:
            raise FileNotFoundError(p)
        p.parent.mkdir(exist_ok=True, parents=True)
        time.sleep(1)
        data = subprocess.check_output(
            [
                "curl",
                "-fsS",
                "--retry",
                "2",
                "--max-time",
                "45",
                "-G",
                URL,
                "--data-urlencode",
                f"indexCode={code}",
                "--data-urlencode",
                f"startDate={year}0101",
                "--data-urlencode",
                f"endDate={year}1231",
            ]
        )
    else:
        data = p.read_bytes()
    raw = json.loads(data)
    checked(str(raw.get("code")) == "200" and raw.get("data"), f"invalid CSI history {code} {year}")
    f = pd.DataFrame(raw["data"])
    checked(set(f.indexCode) == {code}, "CSI code changed")
    f.index = pd.to_datetime(f.tradeDate, format="%Y%m%d").dt.strftime("%Y-%m-%d")
    expected = [d for d in calendar() if d.startswith(str(year))]
    removed = f.index.difference(expected).tolist()
    if (
        f.index[0] == f"{year}-01-01"
        and f.index[1] == expected[0]
        and f.close.iloc[0] == f.close.iloc[1]
    ):
        f = f.iloc[1:]
    # The CSI chart has a non-session observation on Dragon Boat Festival.
    # June 19's reported change is measured from June 15. Never compound the extra row.
    if code == "H00300" and year == 2018 and "2018-06-18" in f.index:
        day = f.loc["2018-06-18"]
        delta = f.at["2018-06-19", "close"] - f.at["2018-06-15", "close"]
        checked(
            day.tradingVol == day.tradingValue == 0
            and abs(delta - f.at["2018-06-19", "change"]) < 0.011,
            "unconfirmed non-session",
        )
        f = f.drop(index="2018-06-18")
    checked(
        f.index.tolist() == expected and (np.isfinite(f.close) & f.close.gt(0)).all(),
        f"incomplete {code} {year} {len(f)} / {len(expected)}",
    )
    if not p.is_file():
        p.write_bytes(data)
    print(code, year, len(f), flush=True)
    return f.close.rename(code), dict(sha256=sha(p), removed_non_sessions=removed)


def build(online=False):
    paths = {}
    out = {}
    for code in ("000300", "H00300"):
        parts = []
        for year in range(2016, 2020):
            series, digest = historical(code, year, online)
            parts.append(series)
            paths[f"{code}-{year}.json"] = digest
        out[code] = pd.concat(parts)
    old = pd.DataFrame(out)
    current = pd.read_parquet(DATA / "benchmarks.parquet")[list(out)]
    frame = pd.concat([old, current]).rename_axis("date")
    days = [d for d in calendar() if "2016-01-01" <= d <= LAST]
    checked(frame.index.tolist() == days, "incomplete index")
    vendor = pd.read_parquet(
        next((RAW / "indices").glob("sh.000300_*.parquet")),
        filters=[("date", ">=", "2016-01-01"), ("date", "<=", LAST)],
    )
    diff = (vendor.set_index("date").loc[days, "close"].astype(float) - frame["000300"]).abs()
    checked((diff <= 0.011).all(), f"CSI price mismatch {diff.idxmax()} {diff.max()}")
    print("all sessions", len(frame), "maximum gap", diff.max())
    dest = CACHE / "benchmarks.parquet"
    frame.to_parquet(dest)
    write_json(
        dest.with_suffix(".json"),
        dict(
            sha256=sha(dest),
            source=URL,
            sources=paths,
            max_gap=diff.max(),
            rows=len(frame),
            last=days[-1],
        ),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--fetch", action="store_true")
    build(arg.parse_args().fetch)
