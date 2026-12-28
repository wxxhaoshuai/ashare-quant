"""Assemble and verify the extended, dated exchange panel without touching the first study."""

import argparse
import os
from pathlib import Path

import pandas as pd

from flow import CACHE
from flow.history_fetch import REG, spec
from flow.margin import (
    SOURCE,
    load_margin,
    metadata,
    normalized,
    resource,
    resources,
    sessions,
    sh_day,
    sz_day,
    workbook,
)
from growth.design import load
from ingest import ROOT, sha, write_json
from reconcile import checked

HIST = CACHE / "financing_history"
TABLE = HIST / "values.parquet"
MANIFEST = HIST / "manifest.json"


def days():
    plan = spec()
    ds = sessions(plan["from"], plan["through"])
    checked(len(ds) == 491, "历史融资观察期发生变化")
    return ds


def summaries(ds):
    """Require an exact bijection between open days and the SSE summary."""
    combined = {}
    for i in range(0, len(ds), 200):
        batch = ds[i : i + 200]
        path = resource({}, (batch[0], "summary", 1, batch[-1]))
        info = load(path)
        records = info["result"]
        checked(
            len(records) == len(batch) == info["pageHelp"]["total"]
            and records == info["pageHelp"]["data"]
            and sorted(v["opDate"] for v in records)
            == [d.replace("-", "") for d in batch],
            "沪市汇总缺失或日期错误",
        )
        for row in records:
            s = row["opDate"]
            combined[s[:4] + "-" + s[4:6] + "-" + s[6:]] = row
    return combined


def early_check():
    """Dry run incremental validation while the dated downloads are in progress."""
    ds = days()
    sums = summaries(ds)
    dates = [d for d in ds if (SOURCE / d / "sz.xlsx.meta").is_file()]
    if not dates:
        print("等待首个完整交易日")
        return
    folder = HIST / "checks"
    folder.mkdir(parents=True, exist_ok=True)
    for day in dates:
        path = folder / (day + ".json")
        files = {}
        first = load(resource(files, (day, "sh")))
        for page in range(2, first["pageHelp"]["pageCount"] + 1):
            resource(files, (day, "sh", page))
        xlsx = resource(files, (day, "sz"))
        tabs = resource(files, (day, "szcheck"))
        inputs = {
            "daily": {k: v["sha256"] for k, v in files.items()},
            "summary": sums[day],
            "parser": sha(ROOT / "flow/margin.py"),
        }
        if path.is_file() and load(path)["inputs"] == inputs:
            continue
        sh, sh_summary = sh_day(day, sums[day])
        sz, sz_summary = sz_day(day, workbook(xlsx), load(tabs))
        checked(sh and sz, "缺少股票交易明细 " + day)
        write_json(path, {"inputs": inputs, "sh": sh_summary, "sz": sz_summary})
        print(day, len(sh), len(sz), flush=True)
    print(
        f"已跨表复核 {len(dates)}/{len(ds)} 个完整交易日，{min(dates)} 至 {max(dates)}"
    )


def receipt(files, ds, df, info):
    audit = metadata(files, ds, df, info)
    audit.update(
        {
            "schema": "exchange-history-1",
            "reference": sha(REG),
            "assembly": sha(Path(__file__)),
        }
    )
    return audit


def consistent(values, audit):
    """Keep the initial panel frozen, including its shorter cross-day audit."""
    prior, old = load_margin()
    tail = values[values.date >= old["first"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(tail, prior, check_exact=True)
    for d in sorted(old["days"])[1:]:
        checked(audit["days"][d] == old["days"][d], "重叠区间的融资汇总有差异 " + d)
    checked(
        len(values) > 0
        and values.date.nunique() == len(audit["days"])
        and not values.duplicated(["date", "code"]).any(),
        "历史融资记录缺日或重复",
    )
    checked(
        (values.buy >= 0).all()
        and (values.balance >= 0).all()
        and values.repay.isna().eq(values.code.str.startswith("sz.")).all(),
        "金额或缺失状态异常",
    )


def build(verify=False):
    ds = days()
    files = resources(ds)
    values, info = normalized(ds)
    audit = receipt(files, ds, values, info)
    consistent(values, audit)
    if MANIFEST.is_file() or verify:
        checked(
            TABLE.is_file()
            and MANIFEST.is_file()
            and load(MANIFEST) == dict(audit, values=sha(TABLE)),
            "历史融资复算与归档不符",
        )
        pd.testing.assert_frame_equal(pd.read_parquet(TABLE), values, check_exact=True)
    else:
        HIST.mkdir(parents=True, exist_ok=True)
        temp = TABLE.with_suffix(f".{os.getpid()}.part")
        values.to_parquet(temp, index=False, compression="zstd")
        temp.replace(TABLE)
        write_json(MANIFEST, dict(audit, values=sha(TABLE)))
    return values, load(MANIFEST)


def read():
    ds = days()
    saved = load(MANIFEST)
    checked(saved["values"] == sha(TABLE), "交易所金额档案发生变化")
    values = pd.read_parquet(TABLE)
    files = resources(ds)
    audit = receipt(files, ds, values, saved["days"])
    checked(saved == dict(audit, values=sha(TABLE)), "原件、交易日或解析版本变化")
    consistent(values, audit)
    return values, saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "build", "verify"])
    action = parser.parse_args().action
    if action == "check":
        early_check()
    else:
        _, audit = build(verify=action == "verify")
        print("历史交易所明细", audit["summary"])
