"""Official CSI total return and price series, reconciled to BaoStock trading sessions."""

import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

from ingest import DATA, RAW, THROUGH, sha, write_json
from universe import calendar

URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"


def get(code, year, online):
    loc = RAW / "indices" / f"{code}-{year}.json"
    if not loc.exists():
        if not online:
            raise FileNotFoundError(loc)
        time.sleep(1)
        stop = min(f"{year}1231", THROUGH.replace("-", ""))
        output = subprocess.check_output(
            [
                "curl",
                "-fsS",
                "--max-time",
                "45",
                "--retry",
                "2",
                "-G",
                URL,
                "--data-urlencode",
                f"indexCode={code}",
                "--data-urlencode",
                f"startDate={year}0101",
                "--data-urlencode",
                f"endDate={stop}",
            ]
        )
        response = json.loads(output)
        if str(response["code"]) != "200" or not response["data"]:
            raise ValueError(f"invalid official index response {code} {year}")
        loc.write_bytes(output)
    data = pd.DataFrame(json.loads(loc.read_bytes())["data"])
    if set(data.indexCode) != {code} or data.tradeDate.duplicated().any():
        raise ValueError("bad index key")
    data.index = pd.to_datetime(data.tradeDate, format="%Y%m%d").dt.strftime("%Y-%m-%d")
    expected = [d for d in calendar() if d.startswith(str(year)) and d <= THROUGH]
    extra = data.index.difference(expected).tolist()
    if (
        expected[0] != f"{year}-01-01"
        and extra == [f"{year}-01-01"]
        and data.close.iloc[0] == data.close.iloc[1]
    ):
        # The public chart can repeat the first trading close at the requested left boundary.
        data = data.loc[expected]
    if data.index.tolist() != expected or not (np.isfinite(data.close) & data.close.gt(0)).all():
        raise ValueError(
            f"incomplete or invalid {code} {year}, {extra[:3]}, {len(data)}/{len(expected)}"
        )
    return data.close.rename(code), dict(file=loc.name, sha256=sha(loc), removed_non_sessions=extra)


def build(holdout=False, online=False):
    prices = pd.read_parquet(next((RAW / "indices").glob("sh.000300_*.parquet"))).set_index("date")
    result = []
    sources = []
    for code in ["H00300", "000300", "H00984"]:
        parts = []
        for year in range(2020, 2027 if holdout else 2025):
            s, source = get(code, year, online)
            parts.append(s)
            sources.append(source)
        result.append(pd.concat(parts))
    frame = pd.concat(result, axis=1)
    gap = (prices.loc[frame.index, "close"].astype(float) - frame["000300"]).abs()
    if gap.max() > 0.011 or gap.isna().any():
        raise ValueError(f"CSI/BaoStock price disagreement {gap.idxmax()} {gap.max()}")
    frame.index.name = "date"
    basename = "benchmarks_all" if holdout else "benchmarks"
    frame.to_parquet(DATA / f"{basename}.parquet")
    write_json(
        DATA / f"{basename}_checks.json",
        dict(
            source=URL,
            files=sources,
            max_gap=gap.max(),
            rows=len(frame),
            first=frame.index[0],
            last=frame.index[-1],
        ),
    )
    print("verified", len(frame), "trading dates. Max CSI/BaoStock index gap", gap.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    build(args.holdout, args.fetch)
