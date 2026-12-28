"""Isolated extension of the exchange history. Query one public resource at a time."""

import argparse
import subprocess
import time
from importlib.util import module_from_spec, spec_from_file_location

import pandas as pd

from alpha import DATA, ROOT
from alpha.common import guard, read, sha, write

STORE = DATA / "financing"
RAW = STORE / "raw"
STAMP = STORE / "manifest.json"
PRICES = STORE / "values.parquet"
START = "2021-12-01"
STOP = "2024-12-03"


def parser():
    # Private module namespace leaves all of the earlier studies' paths untouched.
    spec = spec_from_file_location("alpha_source_margin", ROOT / "flow" / "margin.py")
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    m.SOURCE = RAW

    def reliable(url, ref):
        # Bounded retries of upstream timeouts and gateway errors only.
        cmd = [
            "curl",
            "-q",
            "--silent",
            "--compressed",
            "--show-error",
            "--max-time",
            "45",
            "--max-filesize",
            "3000000",
            "--referer",
            ref,
            "--write-out",
            "%{http_code}",
            url,
        ]
        for delay in (12, 45, 120, None):
            time.sleep(1.5)
            r = subprocess.run(cmd, capture_output=True, check=False)
            status = r.stdout[-3:]
            if r.returncode == 0 and status == b"200":
                return r.stdout[:-3]
            transient = (
                r.returncode in (16, 18, 28, 52, 55, 56, 92)
                and status in (b"000", b"200")
            ) or (not r.returncode and status in (b"502", b"503", b"504"))
            if not transient or delay is None:
                raise RuntimeError(
                    f"交易所请求失败 {status!r} curl={r.returncode} {url}"
                )
            print(
                "上游网关或传输错误",
                status,
                r.returncode,
                "等待秒数",
                delay,
                flush=True,
            )
            time.sleep(delay)

    m.download = reliable
    return m


def sample(fetch=False):
    m = parser()
    days = m.sessions(START, STOP)
    for date in (days[0], days[len(days) // 2], days[-1]):
        keys = {}
        first = read(m.resource(keys, (date, "sh"), fetch=fetch))
        for j in range(2, first["pageHelp"]["pageCount"] + 1):
            m.resource(keys, (date, "sh", j), fetch=fetch)
        detail = read(m.resource(keys, (date, "szcheck"), fetch=fetch))
        book = m.resource(keys, (date, "sz"), fetch=fetch)
        span = m.resource(keys, (date, "summary", 1, date), fetch=fetch)
        summary = read(span)["result"]
        guard(
            len(summary) == 1 and summary[0]["opDate"] == date.replace("-", ""),
            "汇总日期不符",
        )
        sh, _ = m.sh_day(date, summary[0])
        sz, _ = m.sz_day(date, m.workbook(book), detail)
        print("样本", date, len(sh), len(sz), len(keys), "份凭证核对", flush=True)


def collect(fetch=False, verify=False):
    m = parser()
    days = m.sessions(START, STOP)
    guard(len(days) == 729, "延期日历变化")
    files = m.resources(days, fetch=fetch and not STAMP.exists())
    print("融资公开原件", len(files), "份，逐笔校验", flush=True)
    tab, info = m.normalized(days)
    meta = m.metadata(files, days, tab, info)
    guard(
        tab.date.unique().tolist() == days
        and not tab.duplicated(["date", "code"]).any(),
        "融资记录缺日或重复",
    )
    if STAMP.exists() or verify:
        prior = read(STAMP)
        guard(prior == dict(meta, values=sha(PRICES)), "扩展融资凭证不一致")
        pd.testing.assert_frame_equal(pd.read_parquet(PRICES), tab, check_exact=True)
    else:
        write(PRICES, tab.to_parquet(index=False, compression="zstd"))
        write(STAMP, dict(meta, values=sha(PRICES)), sealed=True)
    print(f"{START} 至 {STOP} · {len(days)} 日 · {len(tab)} 行，核对通过", flush=True)
    return tab, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--sample", action="store_true")
    a = p.parse_args()
    if a.sample:
        sample(a.fetch)
    else:
        collect(fetch=a.fetch, verify=not a.fetch)
