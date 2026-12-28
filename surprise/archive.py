"""Resumable, bounded reads from public feeds. One request at a time, no cookies or tokens."""

import gzip
import json
import math
import os
import re
import subprocess
import time
from datetime import date, datetime, timedelta
from urllib.parse import urlencode

from growth.design import load
from ingest import SHANGHAI, write_json
from reconcile import checked
from surprise import END, SEASONS, START, STORE, day, digest, fingerprint, now, tickers

SOURCES = {
    "figures": "https://datacenter-web.eastmoney.com/api/data/v1/get",
    "orgs": "https://www.cninfo.com.cn/new/data/szse_stock.json",
    "catalog": "https://www.cninfo.com.cn/new/hisAnnouncement/query",
    "research": "https://reportapi.eastmoney.com/report/list",
}
REPORTS = {
    "forecast": "RPT_PUBLIC_OP_NEWPREDICT",
    "flash": "RPT_FCI_PERFORMANCEE",
    "actual": "RPT_LICO_FN_CPD",
}
KEYWORDS = {"guidance": "业绩预", "brief": "业绩快报"}
RAW = STORE / "raw"
_last = 0.0


def request(src, params, pdf=None):
    global _last
    if pdf:
        checked(
            re.fullmatch(
                r"https://(?:pdf\.dfcfw\.com/pdf/H3_AP\d{14,19}_1\.pdf|static\.cninfo\.com\.cn/finalpage/\d{4}-\d{2}-\d{2}/\d{10}\.(?:PDF|pdf))",
                pdf,
            ),
            "PDF 地址未列入白名单",
        )
        url = pdf
    else:
        url = SOURCES[src]
    query = urlencode(params)
    post = src == "catalog"
    if query and not post:
        url += "?" + query
    ref = (
        "https://www.cninfo.com.cn/"
        if "cninfo.com.cn" in url
        else "https://data.eastmoney.com/"
    )
    args = [
        "curl",
        "-qfsS",
        "--max-time",
        "35",
        "--connect-timeout",
        "10",
        "--proto",
        "=https",
        "--max-filesize",
        str((16 if pdf else 6) * 1024**2),
        "-H",
        "Referer: " + ref,
        *(["-d", query] if post else []),
        url,
    ]
    for attempt in range(3):
        time.sleep(max(0.0, _last + 0.62 - time.monotonic()))
        p = subprocess.run(args, capture_output=True, timeout=45, check=False)
        _last = time.monotonic()
        if not p.returncode and p.stdout:
            return p.stdout
        if pdf and b"404" in p.stderr:
            raise FileNotFoundError("公开原件返回 404")
        if p.returncode in (6, 63) or b"403" in p.stderr or b"429" in p.stderr:
            break
        if attempt < 2:
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(
        f"{src} 公开来源访问失败 (curl {p.returncode})，已保留此前的缓存"
    )


def read_receipt(path, expected=None):
    record = load(path)
    sha = record["sha256"]
    checked(
        re.fullmatch("[0-9a-f]{64}", sha)
        and (expected is None or record["query"] == expected)
        and record["url"] == SOURCES[record["source"]],
        "来源回执不一致",
    )
    raw = gzip.decompress((RAW / "objects" / (sha + ".gz")).read_bytes())
    checked(digest(raw) == sha, "原始响应摘要不符")
    stamp = datetime.fromisoformat(record["observed"])
    checked(stamp.tzinfo and stamp <= datetime.now(SHANGHAI), "抓取时间异常")
    return record, json.loads(raw)


def save_blob(raw, where):
    where.parent.mkdir(parents=True, exist_ok=True)
    if where.exists():
        checked(where.read_bytes() == raw, "已归档对象发生冲突")
        return
    part = where.with_suffix(f".{os.getpid()}.part")
    part.write_bytes(raw)
    part.replace(where)


def obtain(folder, name, src, params, validate):
    path = folder / (name + ".json")
    if path.exists():
        record, data = read_receipt(path, params)
        checked(record["source"] == src, "数据源不一致")
        return validate(data)
    raw = request(src, params)
    parsed = validate(json.loads(raw))
    sha = digest(raw)
    obj = RAW / "objects" / (sha + ".gz")
    if not obj.exists():
        save_blob(gzip.compress(raw, compresslevel=6, mtime=0), obj)
    checked(digest(gzip.decompress(obj.read_bytes())) == sha, "归档失败")
    write_json(
        path,
        {
            "sha256": sha,
            "query": params,
            "source": src,
            "url": SOURCES[src],
            "observed": now(),
        },
    )
    return parsed


def partitions(items, size):
    for off in range(0, len(items), size):
        yield items[off : off + size]


def periods(start, end):
    return [
        p
        for y in range(int(start[:4]), int(end[:4]) + 1)
        for s in SEASONS
        if start <= (p := f"{y}-{s}") <= end
    ]


def rows_of(resp, kind, codes, period):
    if (
        resp.get("code") == 9201
        and resp.get("result") is None
        and resp.get("message") == "返回数据为空"
    ):
        return [], 1, 0
    checked(
        resp.get("success") and resp.get("result"),
        f"{kind} {period} 数据源异常 {str(resp.get('code'))[:10]} {str(resp.get('message'))[:36]}",
    )
    out = resp["result"]
    rows = out["data"]
    field = "REPORTDATE" if kind == "actual" else "REPORT_DATE"
    checked(
        all(
            r["SECURITY_CODE"] in codes
            and r[field][:10] == period
            and (kind != "forecast" or str(r.get("PREDICT_FINANCE_CODE")) == "004")
            for r in rows
        ),
        "财务数据的证券、报告期或科目不匹配",
    )
    return rows, max(1, out["pages"]), out["count"]


class PaginationDrift(ValueError):
    """A changing result set must never be treated as a complete page sequence."""


def collect_pages(folder, key, source, query, validate, identity, page_key):
    total, pages, page, seen = None, 1, 1, set()
    while page <= pages:
        rows, n, count = obtain(
            folder, f"{key}-{page:03d}", source, {**query, page_key: page}, validate
        )
        if total is None:
            total, pages = count, n
        if not (n == pages <= 100 and count == total):
            raise PaginationDrift(f"{key} 翻页时总数变化")
        for row in rows:
            ident = identity(row)
            if ident in seen:
                raise PaginationDrift(f"{key} 分页有重叠")
            seen.add(ident)
        page += 1
    if len(seen) != total:
        raise PaginationDrift(f"{key} 分页不完整")
    return total


def current(folder, start, end, codes):
    # It is legitimate for guidance for a fiscal quarter to precede its end.
    # Store only announcements already made, never a future actual or flash report.
    period = end[:4] + "-" + SEASONS[(int(end[5:7]) - 1) // 3]
    return figures(folder, period, period, codes, only_forecasts=True)


def figures(folder, start, end, codes, only_forecasts=False):
    count = 0
    checked(
        periods(start, end), "财务采集区间必须包含报告期末日，请将起日提前到上一季末"
    )
    for period in periods(start, end):
        for kind, report in REPORTS.items():
            if only_forecasts and kind != "forecast":
                continue
            col = "REPORTDATE" if kind == "actual" else "REPORT_DATE"
            for idx, group in enumerate(partitions(codes, 340)):
                quoted = ",".join(f'"{c}"' for c in group)
                flt = f"({col}='{period}')(SECURITY_CODE in ({quoted}))"
                if kind == "forecast":
                    flt += '(PREDICT_FINANCE_CODE="004")'
                q = {
                    "reportName": report,
                    "columns": "ALL",
                    "source": "WEB",
                    "client": "WEB",
                    "pageSize": 500,
                    "sortColumns": "SECURITY_CODE",
                    "sortTypes": "1",
                    "filter": flt,
                }
                count += collect_pages(
                    folder,
                    f"{period}-{kind}-{idx:02d}",
                    "figures",
                    q,
                    lambda data, k=kind, g=group, p=period: rows_of(data, k, g, p),
                    fingerprint,
                    "pageNumber",
                )
        print(period, "累计财务记录", count, flush=True)
    return count


def listing(resp, subset, start, end, keyword):
    rows = resp["announcements"] or []
    count = resp["totalRecordNum"]
    checked(
        type(count) is int
        and 0 <= count <= 3000
        and sum(r["secCode"] in subset for r in rows) >= len(rows) / 2
        and all(
            isinstance(r["announcementTitle"], str)
            and start
            <= datetime.fromtimestamp(r["announcementTime"] / 1000, SHANGHAI)
            .date()
            .isoformat()
            <= end
            for r in rows
        ),
        f"巨潮日期或证券筛选失效 {start} {subset[0]} {keyword} {count}",
    )
    return rows, max(1, math.ceil(count / 30)), count


def catalog_pages(folder, key, q, group, word, a, b, excluded):
    try:
        return collect_pages(
            folder,
            key,
            "catalog",
            {**q, "seDate": a + "~" + b},
            lambda d: listing(d, group, a, b, word),
            lambda x: (x["secCode"], str(x["announcementId"])),
            "pageNum",
        )
    except PaginationDrift:
        if a == b:
            raise
        excluded.extend(p.name for p in folder.glob(key + "-[0-9][0-9][0-9].json"))
        first, last = date.fromisoformat(a), date.fromisoformat(b)
        middle = first + (last - first) // 2
        return catalog_pages(
            folder, key + "L", q, group, word, a, middle.isoformat(), excluded
        ) + (
            catalog_pages(
                folder,
                key + "R",
                q,
                group,
                word,
                (middle + timedelta(days=1)).isoformat(),
                b,
                excluded,
            )
        )


def catalog(folder, start, end, codes):
    orgs = obtain(
        folder,
        "orgs",
        "orgs",
        {},
        lambda resp: {
            r["code"]: r["orgId"] for r in resp["stockList"] if r["category"] == "A股"
        },
    )
    checked(set(codes) <= orgs.keys(), "巨潮证券映射缺失")
    count = 0
    excluded = []
    for y in range(int(start[:4]), int(end[:4]) + 1, 2):
        a, b = max(start, f"{y}-01-01"), min(end, f"{y + 1}-12-31")
        for idx, group in enumerate(partitions(codes, 50)):
            stock = ";".join(c + "," + orgs[c] for c in group)
            for label, word in KEYWORDS.items():
                q = {
                    "pageSize": 30,
                    "column": "szse",
                    "tabName": "fulltext",
                    "plate": "",
                    "stock": stock,
                    "searchkey": word,
                    "secid": "",
                    "category": "",
                    "trade": "",
                    "seDate": a + "~" + b,
                    "sortName": "",
                    "sortType": "",
                    "isHLtitle": "false",
                }
                count += catalog_pages(
                    folder, f"{y}-{idx:02d}-{label}", q, group, word, a, b, excluded
                )
            print(a, b, idx + 1, "累计公告索引", count, flush=True)
    return count, sorted(excluded)


def snapshot(family, start=START, end=END, vintage=None):
    checked(
        family
        in (
            "figures",
            "catalog",
            "research",
            "extension",
            "history",
            "current",
            "statements",
            "statement_days",
        ),
        "无效的数据源",
    )
    checked(START <= day(start) <= day(end) <= now()[:10], "时间范围异常")
    vintage = day(vintage or now()[:10])
    checked(end <= vintage <= now()[:10], "快照日超出可用区间")
    if family == "current":
        start = end
        checked(end == vintage == now()[:10], "当季预告只能按实际采集日存档")
    folder = RAW / family / f"{start}_{end}_{vintage}"
    codes = tickers()
    if family == "statements":
        from surprise.statements import collect
    elif family == "statement_days":
        from surprise.statements import collect_days as collect
    elif family in ("research", "extension", "history"):
        from surprise.brokers import extension, history, past_cases, research

        if family == "history" and start[:4] != end[:4]:
            years = {x["date"][:4] for x in past_cases() if start <= x["date"] <= end}
            checked(years, "固定样本中没有这个披露区间的公告")
            for year in sorted(years, reverse=True):
                snapshot(
                    family,
                    max(start, year + "-01-01"),
                    min(end, year + "-12-31"),
                    vintage,
                )
            return
        collect = {"research": research, "extension": extension, "history": history}[
            family
        ]
    else:
        collect = {"figures": figures, "current": current, "catalog": catalog}[family]
    count = collect(folder, start, end, codes)
    excluded = []
    if family in ("catalog", "statements", "statement_days"):
        count, excluded = count
    files = {
        p.name: digest(p.read_bytes())
        for p in sorted(folder.glob("*.json"))
        if p.name != "complete.json"
    }
    manifest = {
        "family": family,
        "start": start,
        "end": end,
        "vintage": vintage,
        "count": count,
        "universe_sha": fingerprint(codes),
        "files": files,
    }
    if excluded:
        manifest["excluded"] = excluded
    receipt = folder / "complete.json"
    if receipt.exists():
        checked(manifest == load(receipt), "快照清单内容发生变化")
    else:
        write_json(receipt, manifest)
    print(family, "核验完成", count, len(files), "页")


if __name__ == "__main__":
    import sys

    snapshot(*sys.argv[1:])
