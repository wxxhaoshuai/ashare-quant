"""One manual, read-only CSI 300 disclosure check. Never request a portfolio subset."""

import argparse
import gzip
import json
import re
from datetime import datetime
from hashlib import sha256

from alpha import ROOT
from alpha.common import guard, read, sha, write
from alpha.safeguard import SESSION, SIGNAL
from forward.clock_cn import CN, iso, now, shift
from surprise.archive import RAW, SOURCES, listing, partitions, read_receipt, request

NEXT = shift(SESSION)
STORE = ROOT / "data" / "next_session" / NEXT
CATALOG = STORE / "catalog"
PDF = STORE / "pdf"
WINDOWS = {
    "recent": (SIGNAL, NEXT, ""),
    "actions": ("2026-12-01", "2026-12-24", "实施"),
    "unlock": ("2026-12-01", "2026-12-24", "限售"),
}
PLAN = ROOT / f"artifacts/forward/signals/{SIGNAL}.json"


def roster():
    orgs = read_receipt(RAW / "catalog/2016-01-01_2026-12-15_2026-12-15/orgs.json")[1]
    by_code = {
        r["code"]: r["orgId"] for r in orgs["stockList"] if r["category"] == "A股"
    }
    codes = sorted(c[3:] for c in read(PLAN)["plan"]["marks"])
    guard(
        len(set(codes)) == len(codes) == 300
        and all(
            re.fullmatch("[0-9]{6}", c) and re.fullmatch("[a-zA-Z0-9]+", by_code[c])
            for c in codes
        ),
        "公开指数名单不符",
    )
    return codes, by_code


def clean(record, receipt):
    code, ident = record["secCode"], str(record["announcementId"])
    date = (
        datetime.fromtimestamp(record["announcementTime"] / 1000, CN).date().isoformat()
    )
    title = re.sub(r"<[^<>]{1,80}>", "", record["announcementTitle"])
    title = " ".join(title.split())
    guard(
        re.fullmatch(r"[0-9]{6}", code)
        and re.fullmatch(r"[0-9]{10}", ident)
        and 0 < len(title) < 420,
        "公告身份异常",
    )
    path = record["adjunctUrl"]
    guard(
        re.fullmatch("finalpage/" + date + "/" + ident + r"\.(pdf|PDF)", path),
        "附件不是对应日期的公告 " + repr(path)[:120],
    )
    return {
        "code": code,
        "name": record["secName"],
        "id": ident,
        "title": title,
        "date": date,
        "url": "https://static.cninfo.com.cn/" + path,
        "observed": receipt["at"],
    }


def obtain(folder, tag, group, orgs, index, *, offline=False):
    start, end, word = WINDOWS[tag]
    total, pages, num = None, 1, 1
    seen = set()
    rows = []
    audit = []
    while num <= pages:
        query = {
            "pageNum": num,
            "pageSize": 30,
            "column": "szse",
            "tabName": "fulltext",
            "plate": "",
            "stock": ";".join(c + "," + orgs[c] for c in group),
            "searchkey": word,
            "secid": "",
            "category": "",
            "trade": "",
            "seDate": start + "~" + end,
            "sortName": "",
            "sortType": "",
            "isHLtitle": "false",
        }
        name = f"batch{index:02}-{num:02}"
        meta = folder / (name + ".json")
        blob = folder / (name + ".json.gz")
        if meta.exists():
            receipt = read(meta)
            guard(
                receipt["query"] == query and receipt["url"] == SOURCES["catalog"],
                "查询变更",
            )
            data = gzip.decompress(blob.read_bytes())
        else:
            guard(not offline, "缺少原始公告页面")
            data = request("catalog", query)
            receipt = {
                "at": iso(now()),
                "url": SOURCES["catalog"],
                "query": query,
                "sha256": sha256(data).hexdigest(),
            }
            write(blob, gzip.compress(data, mtime=0), sealed=True)
            write(meta, receipt, sealed=True)
        guard(
            sha256(data).hexdigest() == receipt["sha256"]
            and receipt["at"][:10] == SESSION,
            "公告原始数据或时间变化",
        )
        result = json.loads(data)
        current, n, count = listing(result, group, start, end, word)
        if total is None:
            total, pages = count, n
        guard(count == total and n == pages <= 100, "分页期间公告数量变化")
        for raw in current:
            k = raw["secCode"], str(raw["announcementId"])
            guard(k not in seen, "同批次中记录重复")
            seen.add(k)
            if k[0] in group:
                rows.append(clean(raw, receipt))
        audit.append((name, sha(meta), len(current)))
        num += 1
    guard(len(seen) == total, "翻页有缺失")
    return rows, audit


def pull(tag, stamp):
    codes, orgs = roster()
    folder = CATALOG / tag / stamp
    done = folder / "list.json"
    if done.exists():
        print(tag, len(read(done)["rows"]), folder)
        return
    guard(iso(now())[:10] == SESSION, "仅收集当日实际可得披露")
    rows, receipts = [], []
    for i, g in enumerate(partitions(codes, 50)):
        records, pages = obtain(folder, tag, g, orgs, i)
        rows.extend(records)
        receipts.extend(pages)
        print(tag, i + 1, "of 6", len(records), "in", len(pages), "pages", flush=True)
    guard(
        len({(x["code"], x["id"]) for x in rows}) == len(rows)
        and {r["code"] for r in rows} <= set(codes),
        "证券或公告重复",
    )
    report = {
        "through": iso(now()),
        "scope": WINDOWS[tag],
        "roster": codes,
        "pages": receipts,
        "rows": rows,
    }
    write(done, report, sealed=True)
    print(done, len(rows), flush=True)


def verified(tag, path):
    """Rebuild a complete manifest without making any request."""
    codes, orgs = roster()
    manifest = read(path)
    rows, receipts = [], []
    for i, g in enumerate(partitions(codes, 50)):
        records, pages = obtain(path.parent, tag, g, orgs, i, offline=True)
        rows.extend(records)
        receipts.extend(pages)
    guard(
        manifest["scope"] == list(WINDOWS[tag])
        and manifest["roster"] == codes
        and manifest["rows"] == rows
        and manifest["pages"] == [list(x) for x in receipts]
        and all(r["observed"] <= manifest["through"] for r in rows)
        and manifest["through"] <= iso(now())
        and manifest["through"][:10] == SESSION
        and len({(x["code"], x["id"]) for x in rows}) == len(rows),
        "公告清单与快照不符",
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="巨潮全体成分股资料，按本机接收时间归档"
    )
    parser.add_argument("windows", nargs="+", choices=WINDOWS)
    parser.add_argument("--batch")
    args = parser.parse_args()
    tag = args.batch or now().strftime("%Y%m%d-%H%M%S")
    guard(re.fullmatch(r"[0-9]{8}-[0-9]{6}", tag), "请提供采集批次")
    print("batch", tag, flush=True)
    for window in args.windows:
        pull(window, tag)
