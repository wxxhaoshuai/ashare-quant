"""Independent unadjusted minute snapshot on the ambiguous trough for simulated A holdings only."""

import io
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

from growth.collect import checked_file
from growth.design import load
from growth.intraday import BASE, CARD, FIELDS, LIMIT, SOURCE, VERSION
from ingest import DATA, sha, write_json
from reconcile import checked
from surprise import digest, now

DAY = "2024-02-05"
STORE = DATA / "quality" / "one" / DAY


def codes(book):
    subset = sorted(x["code"] for x in book["positions"] if x["date"] == DAY)
    checked(len(set(subset)) == len(subset) == 19, "抽查日持仓有变化")
    return subset


def url(c):
    checked(re.fullmatch(r"(sh|sz)\.\d{6}", c), "代码异常")
    market, symbol = c.split(".")
    return f"{BASE}/{SOURCE}/resolve/{VERSION}/data/stock_1m/{market.upper()}/{symbol}.parquet"


def block(code, left, right):
    # Request only the footer and the groups spanning DAY under the pinned revision.
    checked(0 < right <= LIMIT and (left is None or 4 <= left < right), "文件区间异常")
    partial = f"-{right}" if left is None else f"{left}-{right}"
    with TemporaryDirectory() as temp:
        dest = Path(temp) / "partial"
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
                "95",
                "--max-filesize",
                str(LIMIT),
                "--retry",
                "2",
                "--retry-all-errors",
                "--retry-delay",
                "2",
                "-D",
                "-",
                "-H",
                "Range: bytes=" + partial,
                "-o",
                str(dest),
                url(code),
            ],
            timeout=310,
        ).decode("latin1")
        content = dest.read_bytes()
    parts = re.findall(r"(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)", headers)
    checked(parts and len(content) <= LIMIT, "数据源不支持分段")
    a, b, n = map(int, parts[-1])
    expected = (n - right, n - 1) if left is None else (left, right)
    checked(
        (a, b) == expected and len(content) == b - a + 1 and b < n <= LIMIT,
        "分段尺寸不匹配",
    )
    versions = re.findall(r"(?im)^x-repo-commit:\s*(\w+)", headers)
    checked(all(x == VERSION for x in versions), "数据版本变化")
    return n, content


def download(c):
    dest = STORE / f"{c}.parquet"
    if dest.exists() and dest.with_suffix(".json").exists():
        checked_file(dest)
        return c
    n, tail = block(c, None, 65536)
    length = int.from_bytes(tail[-8:-4], "little") + 8
    checked(
        tail[-4:] == b"PAR1" and 8 < length <= min(n, 1024 * 1024), "Parquet 页脚异常"
    )
    if length > len(tail):
        size, tail = block(c, None, length)
        checked(size == n, "版本发生变化")
    buf = io.BytesIO(b"PAR1")
    buf.seek(n - len(tail))
    buf.write(tail)
    meta = pq.read_metadata(buf)
    checked(
        meta.schema.names == FIELDS and 0 < meta.num_rows <= 1_200_000,
        "文件列或尺寸异常",
    )
    records = []
    begin = pd.Timestamp(DAY)
    end = begin + pd.Timedelta(days=1)
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        ts = group.column(FIELDS.index("timestamp")).statistics
        checked(ts and ts.has_min_max, "缺少时间边界")
        if ts.min >= end or ts.max < begin:
            continue
        checked(group.total_byte_size < 125_000_000 and len(records) < 2, "分组过大")
        spans = []
        for j in range(meta.num_columns):
            col = group.column(j)
            a = (
                col.dictionary_page_offset
                if col.has_dictionary_page
                else col.data_page_offset
            )
            spans.append((a, a + col.total_compressed_size - 1))
        left, right = min(s[0] for s in spans), max(s[1] for s in spans)
        checked(4 <= left < right < n - length, "列范围异常")
        size, content = block(c, left, right)
        checked(size == n, "文件尺寸变化")
        buf.seek(left)
        buf.write(content)
        records.append(
            {"group": i, "first": left, "last": right, "sha": digest(content)}
        )
    checked(records, "当日没有数据")
    buf.seek(0)
    with pq.ParquetFile(buf) as archive:
        df = archive.read_row_groups(
            [z["group"] for z in records], use_threads=False
        ).to_pandas()
    day = df.loc[(df.timestamp >= begin) & (df.timestamp < end)].reset_index(drop=True)
    checked(
        len(day) in (240, 241)
        and day.timestamp.is_unique
        and day.timestamp.is_monotonic_increasing
        and day.symbol.eq(c[3:]).all()
        and day.exchange.eq(c[:2].upper()).all(),
        "日期或证券不符",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    day.to_parquet(dest, index=False, compression="zstd")
    write_json(
        dest.with_suffix(".json"),
        {
            "code": c,
            "date": DAY,
            "version": VERSION,
            "url": url(c),
            "source": CARD,
            "rows": len(day),
            "retrieved": now(),
            "parts": records,
            "footer": digest(tail[-length:]),
            "sha256": sha(dest),
        },
    )
    return c


def fetch():
    from quality.build import CHECKS, RESULT

    checked(sha(RESULT) == load(CHECKS)["result"], "历史账本不一致")
    names = codes(load(RESULT)["groups"]["statistical"]["accounts"]["1"]["A"])
    errors = []
    with ThreadPoolExecutor(max_workers=3) as workers:
        futures = {workers.submit(download, c): c for c in names}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                print(i, "/", len(futures), f.result(), flush=True)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print(futures[f], type(exc).__name__, str(exc)[:200], flush=True)
                errors.append(futures[f])
    checked(not errors, "缺少记录 " + ",".join(errors))


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch", action="store_true", required=True)
    cli.parse_args()
    fetch()
