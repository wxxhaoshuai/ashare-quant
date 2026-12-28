"""Original annual report summaries for checking the retrospective labels separately."""

import re
import unicodedata
from collections import defaultdict
from datetime import datetime

from disclosures.collect import source as cn_url
from disclosures.infer import clean
from ingest import SHANGHAI
from reconcile import checked
from surprise.archive import RAW, catalog_pages, obtain, partitions
from surprise.brokers import design, extra_cases, past_cases
from surprise.sources import figures, first_versions, pages

KEYWORD = "报告摘要"


def normalized_title(title):
    text = clean(title).translate(
        str.maketrans("零一二三四五六七八九〇", "01234567890")
    )
    return re.sub(r"[()_]", "", text).replace("年度业绩公告年度", "年年度")


def annual_panel():
    return design()["cases"] + extra_cases() + past_cases()


def collect(folder, start, end, codes):
    """Independent of coverage, direction and later prices. Use all fixed report years."""
    groups = defaultdict(set)
    for case in annual_panel():
        if case["code"] not in codes:
            continue  # Two phase-4 comparison records outside the 667-name panel.
        groups[int(case["period"][:4]) + 1].add(case["code"])
    orgs = obtain(
        folder,
        "orgs",
        "orgs",
        {},
        lambda resp: {
            r["code"]: r["orgId"] for r in resp["stockList"] if r["category"] == "A股"
        },
    )
    count = 0
    excluded = []
    for y, tickers in sorted(groups.items()):
        a, b = max(f"{y}-01-01", start), min(end, f"{y}-06-30")
        if a > b:
            continue
        for idx, group in enumerate(partitions(sorted(tickers), 25)):
            q = {
                "pageSize": 30,
                "column": "szse",
                "tabName": "fulltext",
                "plate": "",
                "stock": ";".join(c + "," + orgs[c] for c in group),
                "searchkey": KEYWORD,
                "secid": "",
                "category": "",
                "trade": "",
                "seDate": a + "~" + b,
                "sortName": "",
                "sortType": "",
                "isHLtitle": "false",
            }
            count += catalog_pages(
                folder, f"{y}-{idx:02d}", q, group, KEYWORD, a, b, excluded
            )
        print(y - 1, "年报摘要候选累计", count, flush=True)
    return count, sorted(excluded)


def uncovered():
    """Compare titles against disclosure dates without looking at earnings amounts."""
    days = defaultdict(set)
    for r in candidates(primary=True):
        days[(r["code"], r["period"])].add((r["id"], r["date"]))
    facts = first_versions(
        (
            {**r, "observed": m["observed"]}
            for m, rows in pages("figures")
            for r in figures(m, rows)
            if r["kind"] == "actual"
        ),
        ["code", "period"],
    )
    scope = {(c["code"], c["period"]) for c in annual_panel()}
    for r in sorted(facts, key=lambda r: (r["date"], r["code"])):
        key = (r["code"], r["period"])
        if key not in scope:
            continue
        first = min((d for _, d in days[key]), default=None)
        if first != r["date"] or sum(d == first for _, d in days[key]) != 1:
            yield r["code"], r["date"]


def collect_days(folder, start, end, codes):
    """All titles on each missing disclosure day. No keyword or result filter."""
    orgs = obtain(
        folder,
        "orgs",
        "orgs",
        {},
        lambda resp: {
            r["code"]: r["orgId"] for r in resp["stockList"] if r["category"] == "A股"
        },
    )
    count = 0
    excluded = []
    for code, dt in uncovered():
        if not start <= dt <= end:
            continue
        checked(code in codes and code in orgs, "证券映射有误")
        q = {
            "pageSize": 30,
            "column": "szse",
            "tabName": "fulltext",
            "plate": "",
            "stock": code + "," + orgs[code],
            "searchkey": "",
            "secid": "",
            "category": "",
            "trade": "",
            "sortName": "",
            "sortType": "",
            "isHLtitle": "false",
        }
        count += catalog_pages(folder, dt + "-" + code, q, [code], "", dt, dt, excluded)
        print("按披露日补查", dt, code, "累计标题", count, flush=True)
    return count, sorted(excluded)


def statement_pages(primary=False):
    for meta, rows in pages("statements"):
        checked(meta["query"]["searchkey"] == KEYWORD, "年报检索词有变更")
        yield meta, rows
    if not primary and any((RAW / "statement_days").glob("*/complete.json")):
        for meta, rows in pages("statement_days"):
            q = meta["query"]
            a, b = q["seDate"].split("~")
            checked(
                a == b and not q["searchkey"] and ";" not in q["stock"],
                "补录日期或范围不符",
            )
            yield meta, rows


def candidates(primary=False):
    scope = {(c["code"], c["period"]) for c in annual_panel()}
    seen = set()
    for meta, rows in statement_pages(primary):
        codes = {s.split(",")[0] for s in meta["query"]["stock"].split(";")}
        for i, r in enumerate(rows):
            title = clean(r["announcementTitle"])
            code = r["secCode"]
            day = (
                datetime.fromtimestamp(r["announcementTime"] / 1000, SHANGHAI)
                .date()
                .isoformat()
            )
            year = str(int(day[:4]) - 1)
            period = year + "-12-31"
            if code not in codes or (code, period) not in scope:
                continue
            normalized = normalized_title(title)
            explicit = bool(
                re.search(year + r"年(?:年度|度|年报)?报告摘要$", normalized)
            )
            # In the direct-date results, some summary titles omit the
            # year or 摘要. Limit downloads, then require proof on the cover.
            supplement = (
                not meta["query"]["searchkey"]
                and 0 < r["adjunctSize"] <= 2048
                and bool(
                    re.search(r"年报摘要$|" + year + r"年(?:年)?度报告$", normalized)
                )
            )
            if not (explicit or supplement) or re.search(
                r"更正|修订|更新|补充|修改|提示|英文|取消|撤销|公告|摘要的|摘要之",
                normalized,
            ):
                continue
            ident = str(r["announcementId"])
            if ident in seen:
                continue
            seen.add(ident)
            url = "https://static.cninfo.com.cn/" + r["adjunctUrl"]
            checked(
                url.lower() == cn_url({"date": day, "id": ident}).lower(),
                "年报路径与披露标识不符",
            )
            yield {
                "kind": "annual",
                "id": ident,
                "code": code,
                "period": period,
                "url": url,
                "title": title,
                "date": day,
                "source": meta["key"],
                "offset": i,
            }


def groups():
    pool = defaultdict(list)
    for row in candidates():
        pool[row["code"], row["period"]].append(row)
    for rows in pool.values():
        first = min(d["date"] for d in rows)
        yield sorted((d for d in rows if d["date"] == first), key=lambda d: d["id"])


def extra(rows):
    return len(rows) > 1 or not re.sub(r"[()_]", "", rows[0]["title"]).endswith(
        "报告摘要"
    )


def download_rows(extra_only=False):
    rows = [r for group in groups() if not extra_only or extra(group) for r in group]
    return sorted(rows, key=lambda d: (d["date"], d["id"]), reverse=True)


def summary_title(pages_, code, period):
    # Do not merge adjacent numeric fields like "600001 2024" before
    # checking the six-digit security identifier.
    fields = unicodedata.normalize("NFKC", " ".join(" ".join(p) for p in pages_[:3]))
    return bool(
        re.search(r"(?<!\d)" + re.escape(code) + r"(?!\d)", fields)
        and re.search(rf"{period[:4]}年(?:年度|度)?报告摘要", normalized_title(fields))
    )


def resolve(group):
    from surprise.paper_check import text_pages
    from surprise.pdf_guard import UnreadablePDF
    from surprise.pdfs import original

    if not extra(group):
        return group[0]
    refs = [original(x) for x in group]
    if not all(refs):
        return None
    copies = []
    try:
        for row, ref in zip(group, refs, strict=True):
            pages_ = text_pages(ref[0], 3)
            if summary_title(pages_, row["code"], row["period"]):
                copies.append((row, ref))
                continue
            # A full annual report and its abstract can share the same
            # catalogue title. Discard only an identifiable full report.
            cover = clean("".join("".join(p) for p in pages_))
            if row["code"] not in cover or not re.search(
                row["period"][:4] + r"年(?:年度|度)?报告(?!摘要)", cover
            ):
                return None
        if not copies:
            return None
        if len({ref[1]["sha256"] for _, ref in copies}) > 1:
            # Different PDF containers require equality of the text on
            # every page, not a match of the reported profit alone.
            content = [text_pages(ref[0], 129) for _, ref in copies]
            if len(content[0]) > 128 or any(x != content[0] for x in content[1:]):
                return None
    except UnreadablePDF:
        return None
    return copies[0][0]


def selected():
    result = [item for group in groups() if (item := resolve(group))]
    return sorted(result, key=lambda d: (d["date"], d["id"]), reverse=True)
