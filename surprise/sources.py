"""Normalize source dates, amounts, identities and document versions, preserving the raw page."""

import re
from collections import defaultdict
from datetime import datetime

from disclosures.collect import source as cn_url
from disclosures.evidence import REVISION, TITLE
from disclosures.evidence import period as period_of
from disclosures.infer import clean
from growth.design import load
from ingest import ROOT, SHANGHAI, sha
from reconcile import checked
from surprise import cents, day, fingerprint, tickers
from surprise.archive import RAW, REPORTS, read_receipt, rows_of
from universe import Universe, identifier


def snapshots(family):
    found = sorted((RAW / family).glob("*/complete.json"))
    checked(found, f"{family} 没有已完成的快照")
    for path in found:
        info = load(path)
        checked(
            info["family"] == family
            and info["universe_sha"] == fingerprint(tickers())
            and set(info.get("excluded", [])) <= info["files"].keys(),
            "快照范围变化",
        )
        checked(
            path.parent.name
            == "_".join(day(info[k]) for k in ("start", "end", "vintage")),
            "快照日期不一致",
        )
        yield path, info


def pages(family):
    for manifest, m in snapshots(family):
        n = 0
        for file, expected in sorted(m["files"].items()):
            checked(
                re.fullmatch(r"[0-9a-zA-Z_-]+\.json", file) and ".." not in file,
                "不安全的快照路径",
            )
            p = manifest.parent / file
            checked(sha(p) == expected, f"回执摘要不一致 {file}")
            record, obj = read_receipt(p)
            meta = {
                "key": expected,
                "path": str(p.relative_to(ROOT)),
                "sha": record["sha256"],
                "source": record["source"],
                "observed": record["observed"],
                "vintage": m["vintage"],
                "url": record["url"],
                "query": record["query"],
            }
            if file in m.get("excluded", []) or file == "orgs.json":
                continue
            checked(
                meta["source"]
                == {
                    "extension": "research",
                    "history": "research",
                    "current": "figures",
                    "statements": "catalog",
                    "statement_days": "catalog",
                }.get(family, family),
                "页面来源不一致",
            )
            if family in ("figures", "current"):
                (kind,) = [
                    k for k, r in REPORTS.items() if r == record["query"]["reportName"]
                ]
                code_list = re.findall(r'"(\d{6})"', record["query"]["filter"])
                _, _, size = rows_of(obj, kind, code_list, file[:10])
                rows = (obj["result"] or {}).get("data", [])
                checked(size == len(rows), "财报批次不完整")
                if family == "current":
                    checked(
                        kind == "forecast"
                        and all(day(r["NOTICE_DATE"][:10]) <= m["end"] for r in rows),
                        "当季预告含未来日期，停止使用",
                    )
            elif family in ("catalog", "statements", "statement_days"):
                rows = obj["announcements"] or []
            else:
                rows = obj["data"] or []
            n += len(rows)
            yield meta, rows
        checked(n == m["count"], f"{family} 快照记录总数异常")


def normalize_figure(row, kind):
    date = day(row["NOTICE_DATE"][:10])
    period = day(row["REPORTDATE" if kind == "actual" else "REPORT_DATE"][:10])
    update, stamp = None, None
    if kind == "forecast":
        checked(
            row["PREDICT_FINANCE"] == "归属于上市公司股东的净利润", "业绩预告口径错误"
        )
        low, high = (cents(row["PREDICT_AMT_" + key]) for key in ["LOWER", "UPPER"])
    else:
        low = high = cents(row["PARENT_NETPROFIT"])
        update = day(row["UPDATE_DATE"][:10]) if row.get("UPDATE_DATE") else None
        stamp = row.get("EITIME")
        if stamp:
            day(stamp[:10])
    # A late edit may replace an earlier value in a vendor's historical table.
    # This is the earliest conservative reconstruction day, never a verified intraday time.
    usable = max(date, update or date, stamp[:10] if stamp else date)
    if low is None or high is None or low > high:
        usable = None
    if kind != "forecast" and (not stamp or not update or date < period):
        usable = None
    return {
        "code": row["SECURITY_CODE"],
        "name": row["SECURITY_NAME_ABBR"],
        "kind": kind,
        "period": period,
        "date": date,
        "updated": update,
        "vendor_time": stamp,
        "available": usable,
        "low": low,
        "high": high,
        "revenue": cents(row.get("TOTAL_OPERATE_INCOME")),
        "version": fingerprint(row),
    }


def figures(meta, rows):
    (kind,) = [k for k, r in REPORTS.items() if r == meta["query"]["reportName"]]
    for i, r in enumerate(rows):
        f = normalize_figure(r, kind)
        yield dict(**f, source=meta["key"], offset=i)


def title_period(title):
    """A heading hint only. A generic third-quarter title is not proof of cumulative profit."""
    t = clean(title)
    if len(set(re.findall(r"20\d{2}", t))) > 1:
        return None
    m = re.search(
        r"(20\d{2})年?(?:度)?(第一季度|一季度|前三季度|前3季度|第三季度|三季度|半年度|上半年|中期|1[-—至]?[369]月)",
        t,
    )
    if m:
        term = m[2]
        s = (
            "06-30"
            if term in ("上半年", "中期", "半年度") or "6" in term
            else (
                "03-31"
                if "一" in term or term.startswith("1") and "3" in term
                else "09-30"
            )
        )
        return m[1] + "-" + s
    if re.search(r"(?:第[二四]|单)季度", t):
        return None
    return period_of(t) or (
        (m[1] + "-12-31")
        if (m := re.search(r"(20\d{2})年(?:度)?(?:经营)?业绩", t))
        else None
    )


def title_kind(title):
    t = clean(title)
    if re.search(
        "关注函|问询|监管|交易所|法律意见|董事会决议|核查意见|致歉|律师|减值测试|专项说明|风险提示函|股价|波动|股东大会|业绩预告管理|制度|问责|会计师|处罚|业绩预告的说明|承诺履行",
        t,
    ):
        return "other"
    revision = bool(REVISION.search(t) or re.search("勘误|调整公告|差异公告", t))
    if TITLE.search(t):
        return "correction" if revision else "forecast"
    if "业绩快报" in t:
        return "flash_correction" if revision else "flash"
    return "other"


def notices(meta, rows):
    group = {segment.split(",")[0] for segment in meta["query"]["stock"].split(";")}
    for i, r in enumerate(rows):
        code = r["secCode"]
        if code not in group:
            continue
        label = clean(r["announcementTitle"])
        kind = title_kind(label)
        if kind == "other":
            continue
        date = (
            datetime.fromtimestamp(r["announcementTime"] / 1000, SHANGHAI)
            .date()
            .isoformat()
        )
        ident = str(r["announcementId"])
        url = "https://static.cninfo.com.cn/" + r["adjunctUrl"]
        checked(
            url.lower() == cn_url({"date": date, "id": ident}).lower(),
            "巨潮原件路径与公告不一致",
        )
        yield {
            "id": ident,
            "code": code,
            "name": clean(r["secName"]),
            "title": label,
            "date": date,
            "period": title_period(label),
            "kind": kind,
            "url": url,
            "version": fingerprint([ident, code, date, label, url]),
            "source": meta["key"],
            "offset": i,
        }


def first_versions(rows, keys):
    """Preserve the first observed version per natural key for a repeatable retrospective view."""
    chosen = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key not in chosen or row["observed"] < chosen[key]["observed"]:
            chosen[key] = row
    return list(chosen.values())


def member(universe, code, date):
    try:
        return identifier(code) in universe.members(date, date)
    except ValueError:
        return False


def matched(announcements, facts):
    """Use original, unambiguous same-day filings only. No hindsight deletion on a later edit."""
    universe = Universe()
    lookup = defaultdict(list)
    for f in facts:
        if f["kind"] == "forecast":
            lookup[f["code"], f["period"], f["date"]].append(f)
    earlier = set()
    for doc in sorted(
        announcements, key=lambda q: (q["date"], q["kind"] != "correction", q["id"])
    ):
        if doc["kind"] not in ("forecast", "correction") or not doc["period"]:
            continue
        k = doc["code"], doc["period"]
        repeats = k in earlier
        earlier.add(k)
        found = lookup.get((*k, doc["date"]), [])
        if (
            repeats
            or doc["kind"] != "forecast"
            or len(found) != 1
            or not found[0]["available"]
        ):
            continue
        if member(universe, doc["code"], doc["date"]):
            yield doc, found[0]


def financial_sources():
    return (
        ["figures", "current"]
        if any((RAW / "current").glob("*/complete.json"))
        else ["figures"]
    )


def catalogue():
    return first_versions(
        (
            {**r, "observed": m["observed"]}
            for m, t in pages("catalog")
            for r in notices(m, t)
        ),
        ["id"],
    )


def member_files(docs):
    """Download all known member disclosures, plus related corrections after an exit."""
    universe = Universe()
    within = {
        r["id"]
        for r in docs
        if r["kind"] != "other" and member(universe, r["code"], r["date"])
    }
    periods = {
        (r["code"], r["period"], r["kind"].startswith("flash"))
        for r in docs
        if r["id"] in within and r["period"] and r["kind"] in ("forecast", "flash")
    }
    return sorted(
        [
            r
            for r in docs
            if r["id"] in within
            or (
                r["kind"].endswith("correction")
                and (r["code"], r["period"], r["kind"].startswith("flash")) in periods
            )
        ],
        key=lambda r: (r["date"], r["id"]),
        reverse=True,
    )


def targets():
    docs = catalogue()
    facts = first_versions(
        (
            {**r, "observed": m["observed"]}
            for family in financial_sources()
            for m, t in pages(family)
            for r in figures(m, t)
        ),
        ["code", "kind", "period"],
    )
    return sorted(
        matched(docs, facts), key=lambda p: (p[0]["date"], p[0]["id"]), reverse=True
    )
