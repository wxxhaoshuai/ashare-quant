"""Dated public financing activity. No login, imputation, reclassification of trades or estimates."""

import argparse
import json
import os
import re
import subprocess
import time
import warnings
import zipfile
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import openpyxl
import pandas as pd

from flow import CACHE
from growth.design import load
from ingest import RAW, ROOT, SHANGHAI, THROUGH, sha, write_json
from reconcile import checked
from universe import calendar

BASE = CACHE / "margin"
SOURCE = BASE / "raw"
TABLE = BASE / "values.parquet"
MANIFEST = BASE / "manifest.json"
START = "2026-11-09"
SSE = "https://query.sse.com.cn/marketdata/tradedata/queryMargin.do"
SH_REF = "https://www.sse.com.cn/market/othersdata/margin/"
SZSE = "https://www.szse.cn/api/report/ShowReport"
SZ_REF = "https://www.szse.cn/disclosure/margin/margin/index.html"
LIMIT = 2000


def spec(day, kind, page=1, last=None):
    date = day.replace("-", "")
    if kind in ("sh", "summary"):
        detail = kind == "sh"
        params = {
            "isPagination": "true",
            "beginDate": "" if detail else date,
            "endDate": "" if detail else last.replace("-", ""),
            "tabType": "mxtype" if detail else "",
            "stockCode": "",
            "detailsDate": date if detail else "",
        }
        params.update(
            {
                "pageHelp.pageSize": LIMIT,
                "pageHelp.pageNo": page,
                "pageHelp.beginPage": page,
                "pageHelp.cacheSize": 1,
                "pageHelp.endPage": page,
            }
        )
        target = f"{day}/sh_{page}.json" if detail else f"summary/{day}_{last}.json"
        return (
            target,
            SSE + "?" + urlencode(params),
            SH_REF + ("detail/" if detail else "sum/"),
        )
    checked(kind in ("sz", "szcheck"), "未知数据来源")
    binary = kind == "sz"
    params = {
        "SHOWTYPE": "xlsx" if binary else "JSON",
        "CATALOGID": "1837_xxpl",
        "txtDate": day,
    }
    if binary:
        params["TABKEY"] = "tab2"
    else:
        params["tab1PAGENO"] = 1
    target = day + ("/sz.xlsx" if binary else "/sz.json")
    return target, SZSE + ("" if binary else "/data") + "?" + urlencode(params), SZ_REF


def download(url, ref):
    # One request at a time. Never follow redirects, skip TLS checks or retry a rejected access.
    time.sleep(1.5)
    reply = subprocess.run(
        [
            "curl",
            "-q",
            "--fail",
            "--silent",
            "--show-error",
            "--max-time",
            "35",
            "--max-filesize",
            "3000000",
            "--referer",
            ref,
            url,
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    return reply.stdout


def resource(files, args, *, fetch=False):
    uri, url, ref = spec(*args)
    path = SOURCE / uri
    receipt = path.with_suffix(".xlsx.meta" if path.suffix == ".xlsx" else ".meta")
    if not receipt.is_file() and fetch:
        data = download(url, ref)
        checked(50 < len(data) <= 3_000_000, "文件大小异常 " + uri)
        if path.suffix == ".xlsx":
            checked(data.startswith(b"PK"), "未收到公开工作簿 " + uri)
        else:
            raw = json.loads(data)
            if isinstance(raw, list):
                checked(
                    len(raw) == 2
                    and all(not x.get("error") and x["data"] for x in raw),
                    "深市空表 " + uri,
                )
            else:
                checked(
                    raw.get("result")
                    and not raw["actionErrors"]
                    and not raw["fieldErrors"],
                    "沪市空表 " + uri,
                )
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_bytes(data)
        part.replace(path)
        write_json(
            receipt,
            {
                "url": url,
                "referrer": ref,
                "sha256": sha(path),
                "bytes": len(data),
                "retrieved": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            },
        )
    checked(path.is_file() and receipt.is_file(), "缺少交易所原件 " + uri)
    meta = load(receipt)
    checked(
        meta["url"] == url
        and meta["referrer"] == ref
        and sha(path) == meta["sha256"]
        and path.stat().st_size == meta["bytes"],
        "交易所文件与凭证不符 " + uri,
    )
    files[uri] = dict(**meta, receipt_sha256=sha(receipt))
    return path


def sessions(first=START, last=THROUGH):
    dates = [x for x in calendar() if first <= x <= last]
    checked(
        dates and first == dates[0] and last == dates[-1] and last <= THROUGH,
        "起止日需为已存档交易日",
    )
    return dates


def resources(days, *, fetch=False):
    files = {}
    for i in range(0, len(days), 200):
        span = days[i : i + 200]
        resource(files, (span[0], "summary", 1, span[-1]), fetch=fetch)
    for i, d in enumerate(reversed(days), 1):
        first = load(resource(files, (d, "sh"), fetch=fetch))
        pages = first["pageHelp"]["pageCount"]
        checked(
            1 <= pages <= 5
            and len(first["result"]) == min(LIMIT, first["pageHelp"]["total"]),
            "沪市首页有误 " + d,
        )
        for n in range(2, pages + 1):
            resource(files, (d, "sh", n), fetch=fetch)
        resource(files, (d, "szcheck"), fetch=fetch)
        resource(files, (d, "sz"), fetch=fetch)
        if fetch:
            print("沪深历史融资明细", d, i, "/", len(days), flush=True)
    return files


def yuan(value, signed=False):
    """Exchange amounts are reported in whole yuan. Blank is not zero."""
    if isinstance(value, str) and re.fullmatch(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)", value):
        value = int(value.replace(",", ""))
    checked(
        type(value) is int and (signed or value >= 0) and abs(value) < 10**16,
        "融资原表数值/精度异常",
    )
    return value


def security(exchange, code):
    checked(isinstance(code, str) and re.fullmatch(r"\d{6}", code), "证券代码异常")
    if exchange == "sh":
        if code.startswith(("5", "689")):
            return None
        checked(
            code.startswith(("600", "601", "603", "605", "688")),
            "沪市代码范围变化 " + code,
        )
    else:
        checked(exchange == "sz", "交易所未知")
        if code.startswith("1"):
            return None
        checked(code.startswith(("00", "30")), "深市代码范围变化 " + code)
    return exchange + "." + code


def sh_page(raw, day, page, expected):
    meta = raw["pageHelp"]
    rows = raw["result"]
    checked(
        raw["detailsDate"] == day.replace("-", "")
        and raw["tabType"] == "mxtype"
        and not raw["actionErrors"]
        and not raw["fieldErrors"]
        and meta["total"] == expected
        and meta["pageNo"] == page
        and meta["pageSize"] == LIMIT
        and meta["pageCount"] == (expected + LIMIT - 1) // LIMIT
        and meta["data"] == rows
        and 0 < len(rows) == min(expected - (page - 1) * LIMIT, LIMIT)
        and all(x["opDate"] == raw["detailsDate"] for x in rows),
        f"沪市分页日期或行数异常 {day} 第 {page} 页",
    )
    return rows


def sh_day(day, summary):
    first = load(SOURCE / day / "sh_1.json")
    n = first["pageHelp"]["total"]
    rows = sh_page(first, day, 1, n)
    for i in range(2, (n + LIMIT - 1) // LIMIT + 1):
        rows.extend(sh_page(load(SOURCE / day / f"sh_{i}.json"), day, i, n))
    checked(
        n == len({x["stockCode"] for x in rows}) == len(rows), "沪市代码缺漏 " + day
    )
    kept = []
    total_buy = total_bal = total_repay = 0
    for x in rows:
        code = security("sh", x["stockCode"])
        buy = yuan(x["rzmre"])
        balance = yuan(x["rzye"])
        repay = yuan(x["rzche"], signed=True)
        total_buy += buy
        total_bal += balance
        total_repay += repay
        if code:
            kept.append((day, code, buy, balance, repay))
    checked(
        summary["opDate"] == day.replace("-", "")
        and total_buy == yuan(summary["rzmre"])
        and total_bal <= yuan(summary["rzye"])
        and yuan(summary["rzye"]) + yuan(summary["rqylje"])
        == yuan(summary["rzrqjyzl"]),
        f"沪市日融资汇总校验不符 {day}",
    )
    info = {
        "securities": n,
        "equities": len(kept),
        "buy_all": total_buy,
        "balance_all": summary["rzye"],
        "repay_all": yuan(summary["rzche"], signed=True),
        "balance_outside": summary["rzye"] - total_bal,
        "repay_outside": summary["rzche"] - total_repay,
    }
    return kept, info


COLUMNS = (
    "证券代码",
    "证券简称",
    "融资买入额(元)",
    "融资余额(元)",
    "融券卖出量(股/份)",
    "融券余量(股/份)",
    "融券余额(元)",
    "融资融券余额(元)",
)


def workbook(path):
    # SZSE's XLSX only states A1 as the extent even when there are >2,000 rows.
    with zipfile.ZipFile(path) as book:
        checked(
            sum(x.file_size for x in book.infolist()) < 20_000_000, "深市报表异常大小"
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Workbook contains no default style.*",
            module="openpyxl.*",
        )
        book = openpyxl.load_workbook(
            path, read_only=True, data_only=True, keep_links=False
        )
    try:
        checked(book.sheetnames == ["融资融券交易明细"], "深市报表名称变化")
        sheet = book.active
        sheet.reset_dimensions()
        header, *rows = sheet.values
        checked(
            header == COLUMNS and rows and all(len(r) == len(header) for r in rows),
            "深市字段或精度变化",
        )
        return rows
    finally:
        book.close()


def displayed(v):
    # JSON display is truncated to 0.01 亿元. Use XLSX only for normalized amounts.
    checked(
        isinstance(v, str) and re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)\.\d\d", v),
        "深市显示精度变化",
    )
    return int(Decimal(v.replace(",", "")) * 100_000_000)


def sz_day(day, rows, tabs):
    # The workbook filename and contents lack a reliable date. Require the matching
    # dated JSON, row count, first-page security values and all-security buy total.
    summary, details = tabs
    for pos, tab in enumerate(tabs, 1):
        m = tab["metadata"]
        checked(
            not tab["error"]
            and m["catalogid"] == "1837_xxpl"
            and m["subname"] == day
            and m["tabkey"] == f"tab{pos}"
            and m["cols"]["jrrzmr"] == "融资买入额<br>(亿元)"
            and m["cols"]["jrrzye"] == "融资余额<br>(亿元)",
            "深市校验页日期或单位不符 " + day,
        )
    first = details["data"]
    checked(
        len(summary["data"]) == 1
        and len(first) == min(20, len(rows)) > 0
        and details["metadata"]["recordcount"]
        == len(rows)
        == len({r[0] for r in rows}),
        "深市工作簿行数或重复代码 " + day,
    )
    kept = []
    total_buy = total_bal = 0
    for i, row in enumerate(rows):
        code = security("sz", row[0])
        buy = yuan(row[2])
        balance = yuan(row[3])
        checked(
            balance + yuan(row[6]) == yuan(row[7]),
            "深市两融余额不符 " + day + " " + row[0],
        )
        if i < len(first):
            check = first[i]
            checked(
                check["zqdm"] == row[0]
                and 0 <= buy - displayed(check["jrrzmr"]) < 1_000_000
                and 0 <= balance - displayed(check["jrrzye"]) < 1_000_000,
                "深市日期页与工作簿明细不符 " + day + " " + row[0],
            )
        total_buy += buy
        total_bal += balance
        if code:
            kept.append((day, code, buy, balance, None))
    aggregate = summary["data"][0]
    low_buy = displayed(aggregate["jrrzmr"])
    low_bal = displayed(aggregate["jrrzye"])
    checked(
        0 <= total_buy - low_buy < 1_000_000 and total_bal < low_bal + 1_000_000,
        "深市汇总对账不符 " + day,
    )
    return kept, {
        "securities": len(rows),
        "equities": len(kept),
        "buy_all": total_buy,
        "balance_all_floor": low_bal,
        "buy_all_floor": low_buy,
        "balance_detail": total_bal,
    }


# A discrepancy is an audit signal, not a corrected price, repayment or trading feature.
# Integer amounts can aggregate small rounding differences across reporting members.
TOLERANCE = 100
AGG_TOLERANCE = 1000


def reconciliation(previous, prior_total, current, totals):
    if not previous:
        return {
            "paired": 0,
            "residual": None,
            "max_abs_residual": None,
            "alert_count": 0,
            "balance_alert": False,
        }
    errors = [
        bal - previous[code] - buy + repay
        for _, code, buy, bal, repay in current
        if code in previous
    ]
    residual = (
        totals["balance_all"] - prior_total - totals["buy_all"] + totals["repay_all"]
    )
    alerts = sum(abs(x) > TOLERANCE for x in errors)
    return {
        "paired": len(errors),
        "residual": residual,
        "max_abs_residual": max(map(abs, errors), default=None),
        "alert_count": alerts,
        "balance_alert": bool(alerts or abs(residual) > AGG_TOLERANCE),
    }


def normalized(days):
    totals = {}
    for i in range(0, len(days), 200):
        span = days[i : i + 200]
        summary = load(SOURCE / spec(span[0], "summary", 1, span[-1])[0])
        checked(
            summary["result"] == summary["pageHelp"]["data"]
            and summary["pageHelp"]["total"] == len(span)
            and sorted(v["opDate"] for v in summary["result"])
            == [d.replace("-", "") for d in span],
            "沪市融资汇总交易日不符",
        )
        totals.update({r["opDate"]: r for r in summary["result"]})
    info, values = {}, []
    previous, prior_total = {}, None
    for day in days:
        sh, shi = sh_day(day, totals[day.replace("-", "")])
        sz, szi = sz_day(
            day, workbook(SOURCE / day / "sz.xlsx"), load(SOURCE / day / "sz.json")
        )
        checked(sh and sz, "沪深明细不全 " + day)
        shi.update(reconciliation(previous, prior_total, sh, shi))
        info[day] = {"sh": shi, "sz": szi}
        previous = {code: balance for _, code, _, balance, _ in sh}
        prior_total = shi["balance_all"]
        values.extend(sh)
        values.extend(sz)
    # Construct nullable integers directly, without casting missing SZ repayments through float.
    df = pd.DataFrame(
        {
            c: pd.array(col, dtype="Int64") if c == "repay" else list(col)
            for c, col in zip(
                ("date", "code", "buy", "balance", "repay"),
                zip(*values, strict=True),
                strict=True,
            )
        }
    )
    df = df.sort_values(["date", "code"]).reset_index(drop=True)
    checked(
        not df.duplicated(["date", "code"]).any()
        and df.repay.isna().eq(df.code.str.startswith("sz.")).all()
        and df[["buy", "balance"]].notna().all().all(),
        "缺失或重复融资明细",
    )
    return df, info


def coverage(values, observations):
    """Return statuses on a caller-supplied date/security grid without filling any gap."""
    grid = observations[["date", "code"]].copy()
    checked(
        not grid.duplicated().any()
        and grid.code.str.fullmatch(r"(?:sh\.6|sz\.[03])\d{5}").all(),
        "融资对齐网格异常",
    )
    pairs = {(d, c[:2]) for d, c in zip(values.date, values.code, strict=True)}
    observed = grid.merge(
        values, how="left", on=["date", "code"], validate="one_to_one"
    )
    observed["status"] = [
        ("未列入当日明细" if (d, c[:2]) in pairs else "缺少当日来源")
        if pd.isna(buy)
        else ("披露买入为零" if buy == 0 else "已披露")
        for d, c, buy in zip(observed.date, observed.code, observed.buy, strict=True)
    ]
    return observed


def metadata(files, days, df, info):
    return {
        "schema": "margin-daily-1",
        "as_of": days[-1],
        "first": days[0],
        "observed_from": min(v["retrieved"] for v in files.values()),
        "observed_through": max(v["retrieved"] for v in files.values()),
        "sources": {
            "sh": SH_REF + "detail/",
            "sh_summary": SH_REF + "sum/",
            "sz": SZ_REF,
        },
        "definition": "交易所融资明细中沪深 A 股，排除基金和 689 存托凭证。只反映融资交易，非市场总资金流或全部主动买卖。",
        "precision": "人民币整数元。沪市买入、余额及偿还取 JSON 明细。深市买入、余额取 Excel，JSON 亿元截位值仅用于校验。深市偿还未列，保留为空。",
        "gaps": "未列入当日明细不补零，不等同于没有存量融资。汇总可能包含已调出标的的余额。缺失来源停止生成。",
        "timing": "日期为交易日，次一交易日起才可使用。历史查询并非当时可见版本的证明。",
        "residual_policy": "沪市同一代码当日余额减前交易日余额、减买入、加偿还。仅报告超阈值差异，不回填，不反推深市偿还。",
        "detail_alert_yuan": TOLERANCE,
        "aggregate_alert_yuan": AGG_TOLERANCE,
        "inputs": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (RAW / "calendar.parquet", Path(__file__))
        },
        "files": files,
        "days": info,
        "summary": {
            "sessions": len(days),
            "rows": len(df),
            "symbols": int(df.code.nunique()),
            "zero_buys": int(df.buy.eq(0).sum()),
            "missing_repay": int(df.repay.isna().sum()),
            "files": len(files),
            "bytes": sum(v["bytes"] for v in files.values()),
            "balance_alert_days": [
                d for d, z in info.items() if z["sh"]["balance_alert"]
            ],
        },
    }


def build(fetch=False, verify=False):
    days = sessions()
    files = resources(days, fetch=fetch)
    df, info = normalized(days)
    audit = metadata(files, days, df, info)
    if verify or MANIFEST.is_file():
        checked(TABLE.is_file() and MANIFEST.is_file(), "缺少融资数据版本")
        checked(
            load(MANIFEST) == dict(audit, values=sha(TABLE)),
            "融资快照与本地原件或实现不一致",
        )
        pd.testing.assert_frame_equal(pd.read_parquet(TABLE), df, check_exact=True)
    else:
        tmp = TABLE.with_suffix(f".{os.getpid()}.part")
        df.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(TABLE)
        write_json(MANIFEST, dict(audit, values=sha(TABLE)))
    return df, load(MANIFEST)


def load_margin():
    """Read and verify the published snapshot without contacting an exchange."""
    audit = load(MANIFEST)
    days = sessions()
    checked(
        audit["as_of"] == days[-1]
        and audit["first"] == days[0]
        and sorted(audit["days"]) == days
        and audit["values"] == sha(TABLE)
        and audit["files"] == resources(days)
        and audit["inputs"]
        == {
            str(p.relative_to(ROOT)): sha(p)
            for p in (RAW / "calendar.parquet", Path(__file__))
        },
        "融资明细或输入版本已变更",
    )
    df = pd.read_parquet(TABLE)
    checked(
        metadata(audit["files"], days, df, audit["days"])
        == {k: v for k, v in audit.items() if k != "values"},
        "融资摘要不一致",
    )
    return df, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument(
        "--fetch", action="store_true", help="仅补齐固定研究期间缺失的交易所原件"
    )
    methods.add_argument(
        "--verify", action="store_true", help="仅从已存原件复算，核对快照"
    )
    args = parser.parse_args()
    _, report = build(**vars(args))
    print(report["first"], report["as_of"], report["summary"])
