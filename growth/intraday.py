"""Independent one-minute evidence. Only 2021-02-18, only positions in the five-minute check.

Public dataset distributed under Apache-2.0. Read only the footer and the
overlapping row group(s) and retain only that trading day. Never a model input.
"""

import argparse
import hashlib
import io
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from growth import minutes
from growth.collect import checked_file
from growth.design import load
from growth.trade import read_account
from ingest import DATA, ROOT, sha, write_json
from paper import immutable
from reconcile import checked

SOURCE = "neigezhu/china-a-share-1min-ohlcv"
VERSION = "ba589a11534825044fe5a6b84838f50ba8d8d188"
BASE = "https://alpha.hf-mirror.com/datasets"
CARD = f"https://huggingface.co/datasets/{SOURCE}/blob/{VERSION}/README.md"
DAY = minutes.DAY
STORE = DATA / "growth_audit" / "minute_1" / DAY
REPORT = ROOT / "reports/growth_intraday.json"
FIELDS = ["symbol", "exchange", "timestamp", "open", "high", "low", "close", "volume", "turnover"]
LIMIT = 32 * 1024 * 1024


def resource(code):
    checked(code in minutes.CODES, "unrelated symbol")
    venue, symbol = code.split(".")
    return f"{SOURCE}/resolve/{VERSION}/data/stock_1m/{venue.upper()}/{symbol}.parquet"


def span(code, first, last):
    checked(0 <= last <= LIMIT and (last > 0 if first is None else 0 <= first <= last), "range")
    spec = f"-{last}" if first is None else f"{first}-{last}"
    with tempfile.TemporaryDirectory(prefix="ohlcv-") as folder:
        path = Path(folder) / "block"
        headers = subprocess.check_output(
            [
                "curl",
                "-qfsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "15",
                "--max-time",
                "90",
                "--max-filesize",
                str(LIMIT),
                "--retry",
                "2",
                "--retry-delay",
                "2",
                "--retry-all-errors",
                "-D",
                "-",
                "-H",
                f"Range: bytes={spec}",
                "-o",
                str(path),
                f"{BASE}/{resource(code)}",
            ]
        ).decode("latin1")
        raw = path.read_bytes()
    ranges = re.findall(r"(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)", headers)
    checked(ranges and len(raw) <= LIMIT, "range request unavailable")
    a, b, n = map(int, ranges[-1])
    versions = re.findall(r"(?im)^x-repo-commit:\s*(\w+)", headers)
    checked(not versions or all(v == VERSION for v in versions), "version mismatch")
    expected = (n - last, n - 1) if first is None else (first, last)
    checked((a, b) == expected and len(raw) == b - a + 1 and n <= LIMIT, "unexpected partial response")
    return n, raw


def download(code):
    dest = STORE / f"{code}.parquet"
    if dest.exists() and dest.with_suffix(".json").exists():
        checked_file(dest)
        return
    n, tail = span(code, None, 65536)
    checked(tail[-4:] == b"PAR1" and n >= len(tail), "not a Parquet footer")
    length = int.from_bytes(tail[-8:-4], "little") + 8
    if length > len(tail):
        checked(length <= min(n, 1024 * 1024), "large footer")
        _, tail = span(code, None, length)
    buf = io.BytesIO()
    buf.write(b"PAR1")
    buf.seek(n - len(tail))
    buf.write(tail)
    meta = pq.read_metadata(buf)
    checked(
        meta.num_columns == len(FIELDS)
        and meta.schema.names == FIELDS
        and 0 < meta.num_rows <= 1200000,
        "unrecognized instrument data",
    )
    start = pd.Timestamp(DAY)
    end = start + pd.Timedelta(days=1)
    pinned = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        stat = group.column(FIELDS.index("timestamp")).statistics
        checked(stat and stat.has_min_max, "no timestamp bounds")
        if stat.max < start or stat.min >= end:
            continue
        checked(group.total_byte_size < 125_000_000, "oversize block")
        blocks = []
        for j in range(meta.num_columns):
            col = group.column(j)
            left = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
            blocks.append((left, left + col.total_compressed_size - 1))
        a, b = min(k for k, _ in blocks), max(k for _, k in blocks)
        checked(4 <= a < b < n - length, "bad column offsets")
        size, raw = span(code, a, b)
        checked(size == n, "changed range")
        buf.seek(a)
        buf.write(raw)
        pinned.append(dict(group=i, first=a, last=b, digest=hashlib.sha256(raw).hexdigest()))
    checked(pinned and len(pinned) <= 2, "unexpected number of selected row groups")
    buf.seek(0)
    with pq.ParquetFile(buf) as file:
        frame = file.read_row_groups([r["group"] for r in pinned], use_threads=False).to_pandas()
    frame = frame.loc[(frame.timestamp >= start) & (frame.timestamp < end)].reset_index(drop=True)
    market, symbol = code.split(".")
    checked(
        0 < len(frame) <= 242
        and frame.timestamp.is_monotonic_increasing
        and frame.timestamp.is_unique
        and frame.symbol.eq(symbol).all()
        and frame.exchange.eq(market.upper()).all(),
        "day not covered",
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    frame.to_parquet(dest, index=False, compression="zstd")
    write_json(
        dest.with_suffix(".json"),
        dict(
            day=DAY,
            code=code,
            path=resource(code),
            card=CARD,
            transport=BASE,
            license="Apache-2.0",
            sha256=sha(dest),
            rows=len(frame),
            bytes=n,
            footer=hashlib.sha256(tail[-length:]).hexdigest(),
            parts=pinned,
        ),
    )


def fetch():
    for code in minutes.CODES:
        download(code)
        doc = load((STORE / f"{code}.json"))
        print(
            code,
            doc["rows"],
            "bars",
            sum(r["last"] - r["first"] + 1 for r in doc["parts"]),
            "bytes",
            flush=True,
        )


def clock():
    return pd.date_range(f"{DAY} 09:30", periods=121, freq="min").append(
        pd.date_range(f"{DAY} 13:01", periods=120, freq="min")
    )


def compare(frame, code, five):
    venue, symbol = code.split(".")
    checked(
        frame.columns.tolist() == FIELDS
        and frame.symbol.eq(symbol).all()
        and frame.exchange.eq(venue.upper()).all()
        and pd.DatetimeIndex(frame.timestamp).tolist() == clock().tolist()
        and five.time.tolist() == minutes.times()
        and five.code.eq(code).all()
        and five.date.eq(DAY).all()
        and five.adjustflag.eq("3").all(),
        "incorrect minute series",
    )
    raw = frame[minutes.OHLC].to_numpy(dtype=float) * 100
    checked(
        np.isfinite(raw).all() and (raw > 0).all() and np.max(np.abs(raw - raw.round())) < 0.01,
        "minute prices off tick",
    )
    fen = raw.round().astype(np.int64)
    o, h, lo, c = fen.T
    checked((h >= np.maximum(o, c)).all() and (lo <= np.minimum(o, c)).all(), "minute extrema")
    checked(
        pd.api.types.is_integer_dtype(frame.volume)
        and frame.volume.ge(0).all()
        and np.isfinite(frame.turnover).all()
        and frame.turnover.ge(0).all(),
        "intraday amounts",
    )
    # The 09:30 auction belongs to the first 5-minute group, not a separate bar at 09:35.
    segment = np.maximum(0, (np.arange(len(frame)) - 1) // 5)
    agg = (
        pd.DataFrame(fen, columns=minutes.OHLC)
        .groupby(segment)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    )
    other = (five[minutes.OHLC].astype(float) * 100).round().astype(np.int64).reset_index(drop=True)
    diff = agg - other
    volume = frame.volume.reset_index(drop=True).groupby(segment).sum().to_numpy()
    # Keep cross-source disagreement as evidence. Even when day totals agree,
    # neither file may replace the other in a risk calculation on that basis.
    vol_delta = volume - five.volume.astype(float).to_numpy()
    checked(
        vol_delta.sum() == 0 and diff.iloc[0].open == 0 and diff.iloc[-1].close == 0,
        "different daily volume/open/close",
    )
    outside = (c < other.low.to_numpy()[segment]) | (c > other.high.to_numpy()[segment])
    return dict(
        rows=len(frame),
        five_bars=len(five),
        different=diff.ne(0).sum().to_dict(),
        different_volume=int((vol_delta != 0).sum()),
        outside=int(outside.sum()),
        comparable=bool(diff.eq(0).all().all() and not vol_delta.any() and not outside.any()),
        high_delta_fen=int(h.max() - other.high.max()),
        low_delta_fen=int(lo.min() - other.low.min()),
        turnover_delta_cny=round(float(frame.turnover.sum() - five.amount.astype(float).sum()), 2),
        first_high_diff_fen=int(diff.high.iloc[0]),
        first_low_diff_fen=int(diff.low.iloc[0]),
        max_abs_fen=diff.abs().max().to_dict(),
    )


def review():
    meta = {}
    for code in minutes.CODES:
        path = checked_file(STORE / f"{code}.parquet")
        five = checked_file(minutes.STORE / path.name)
        header = load(path.with_suffix(".json"))
        checked(
            header["day"] == DAY
            and header["code"] == code
            and header["path"] == resource(code)
            and header["card"] == CARD
            and header["rows"] == len(clock()),
            "wrong minute snapshot",
        )
        detail = compare(pd.read_parquet(path), code, pd.read_parquet(five))
        meta[code] = dict(
            **detail, source=sha(path), receipt=sha(path.with_suffix(".json")), five=sha(five)
        )
    return meta


def pending_peak(holdings, nav, panel, result):
    """Locate 5-minute highs which could cause a 25% breach at or after that interval."""
    by_day = {}
    for r in holdings:
        by_day.setdefault(r["date"], []).append((panel.j[r["code"]], r["shares"]))
    future = [r for r in nav if r["date"] > DAY]

    def value(r, matrix):
        t = panel.t[r["date"]]
        return (
            r["cash"]
            + r["receivable"]
            + sum(q * int(matrix[t, j]) for j, q in by_day.get(r["date"], []))
        )

    checked(
        future and all(value(r, panel.c) == r["equity"] for r in future), "intraday ledger mismatch"
    )
    low, low_day = min((value(r, panel.low), r["date"]) for r in future)
    seen, seen_day = min((min(value(r, panel.o), r["equity"]), r["date"]) for r in future)
    heights = result["rows"]["hi"]
    intraday = result["rows"]["lo"]
    checked(
        len(heights) == len(intraday) == 48 and min(intraday) > low and seen >= low,
        "new low in peak session",
    )
    # Integer fen. The least high that could cause a breach is floor(4 * low / 3) + 1.
    floor = 4 * low // 3 + 1
    certain = 4 * seen // 3 + 1
    times = [
        f"{t[8:10]}:{t[10:12]}" for t, h in zip(minutes.times(), heights, strict=True) if h >= floor
    ]
    bound = max(heights)
    checked(
        bound == result["refined_peak_bound_fen"]
        and (bound - low) / bound == result["upper"]
        and result["sample_peak_fen"] < floor <= certain <= bound,
        "unexpected minute ambiguity",
    )
    return dict(
        possible_interval_end=times,
        low_bound_day=low_day,
        low_bound_fen=low,
        low_observed_day=seen_day,
        low_observed_fen=seen,
        minimum_possible_peak_fen=floor,
        sufficient_peak_fen=certain,
        observed_peak_fen=result["sample_peak_fen"],
        peak_bound_fen=bound,
        upper_even_using_observed_low=(bound - seen) / bound,
    )


def inspect(folder, panel, five):
    checked(
        five["id"] == folder.name and five["day"] == DAY and five["strategy"] == minutes.KEY,
        "different five-minute study",
    )
    sources = review()
    windows = {}
    for mode, result in five["results"].items():
        book = read_account(folder / "peaks" / minutes.KEY / mode, names=["holdings", "nav"])
        windows[mode] = pending_peak(book["holdings"], book["nav"], panel, result)
    data = dict(
        id=folder.name,
        day=DAY,
        source=CARD,
        version=VERSION,
        license="Apache-2.0",
        inputs=sources,
        bars=sum(r["rows"] for r in sources.values()),
        high_diff=sum(r["high_delta_fen"] != 0 for r in sources.values()),
        first_high_diff=sum(r["first_high_diff_fen"] != 0 for r in sources.values()),
        close_diff=sum(r["different"]["close"] for r in sources.values()),
        volume_diff=sum(r["different_volume"] for r in sources.values()),
        five_minute_hash=sha(minutes.REPORT),
        windows=windows,
        applied=False,
        note="只用五分钟和原始日线计算峰值门槛。另一个公开数据集的一分钟行情仅作来源复核，日开盘、收盘和全天成交量吻合，但盘中区间不一致，未据此降低回撤估计。时间标签、取样方式及成交记录覆盖均可能造成偏差，尚不能确定具体原因。",
    )
    checked(
        data["high_diff"] and not all(r["comparable"] for r in sources.values()),
        "revisit cross-source note",
    )
    immutable(REPORT, data)
    print("一分钟独立复核", data["bars"], "条，最高价有差异", data["high_diff"], "只，未收窄回撤区间")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        fetch()
    for key, item in review().items():
        print(key, item["different"], item["first_high_diff_fen"])
    if not args.fetch:
        from growth.study import completed

        folder, study, _ = completed()
        minutes.inspect_books(folder, study)
