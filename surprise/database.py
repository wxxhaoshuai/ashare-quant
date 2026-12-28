"""Rebuildable, source-linked SQLite store. All amounts stored as signed integer fen."""

import json
import re
import sqlite3
from collections import defaultdict

from disclosures import CACHE
from disclosures.collect import collect
from growth.design import load
from ingest import ROOT, sha
from reconcile import checked
from surprise import DB, HOME, cents, day, fingerprint
from surprise.archive import RAW
from surprise.brokers import (
    BROKERS,
    REVIEW,
    REVIEW_SHA,
    dates,
    design,
    extra_cases,
    paper_url,
    past_cases,
    review,
    select,
)
from surprise.cloud import benchmark_rows
from surprise.extract import cached, engine_sha, evidence_state
from surprise.pdfs import original
from surprise.sources import figures, financial_sources, notices, pages


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def insert(db, table, data):
    keys = ",".join('"' + key + '"' for key in data)
    db.execute(
        f'INSERT INTO "{table}"({keys}) VALUES ({",".join("?" for _ in data)})',
        tuple(data.values()),
    )


def query(db, sql, params=()):
    return [dict(row) for row in db.execute(sql, params)]


def initialize(db):
    db.row_factory = sqlite3.Row
    db.executescript((HOME / "schema.sql").read_text())


def connect(path=DB):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def add_page(db, record):
    insert(db, "pages", {**record, "query": encode(record["query"])})


def sample_rows():
    public = {r["id"]: r for r in benchmark_rows()}
    for c in design()["cases"]:
        public[c["id"]] = {"id": c["id"], "date": c["date"]}
        checked(
            collect(public[c["id"]])[1]["sha256"] == c["sha256"], "固定样本哈希不符"
        )
    return public


def add_samples(db, engine):
    """Attach missing comparison PDFs, including nonmembers, without expanding the trading panel."""
    rows = sample_rows()
    existing = {r["id"]: r for r in query(db, "SELECT * FROM filings")}
    for key, row in rows.items():
        pdf, ref = collect(row)
        if key in existing:
            checked(existing[key]["url"] == ref["url"], "公告地址冲突")
            continue
        result = cached(pdf, ref, engine)
        fields = result["identity"]
        path = CACHE / f"{key}.json"
        add_page(
            db,
            {
                "key": sha(path),
                "path": str(path.relative_to(ROOT)),
                "sha": ref["sha256"],
                "source": "sample",
                "observed": ref["observed"],
                "vintage": ref["observed"][:10],
                "url": ref["url"],
                "query": {},
            },
        )
        title = {
            "forecast": "年度业绩预告",
            "correction": "业绩预告更正或修正",
            "flash": "业绩快报",
            "flash_correction": "业绩快报更正或修正",
            "other": "非预告对照",
        }[fields["kind"]]
        data = {
            "id": key,
            "code": fields["code"],
            "name": fields["name"],
            "date": row["date"],
            "period": fields["period"],
            "kind": fields["kind"],
            "url": ref["url"],
            "title": fields["name"] + " · " + title,
        }
        insert(
            db,
            "filing_versions",
            {**data, "version": fingerprint(data), "source": sha(path), "offset": 0},
        )


def link_revisions(db, docs):
    events = defaultdict(list)
    for row in docs:
        if row["kind"] == "other" or not row["period"]:
            continue
        events[row["code"], row["period"], row["kind"].startswith("flash")].append(row)
    for group in events.values():
        for row in group:
            if row["kind"].endswith("correction"):
                continue
            for later in group:
                if later["id"] == row["id"] or later["date"] < row["date"]:
                    continue
                reason = (
                    "修正或更正" if later["kind"].endswith("correction") else "同期多份"
                )
                insert(
                    db,
                    "revisions",
                    {
                        "original_id": row["id"],
                        "replacement_id": later["id"],
                        "effective_day": later["date"],
                        "reason": reason,
                    },
                )


def add_documents(db, engine, recheck=False):
    docs = query(db, "SELECT * FROM filings ORDER BY id")
    link_revisions(db, docs)
    facts = {
        (r["code"], r["period"], r["date"], r["kind"]): r
        for r in query(db, "SELECT * FROM financial WHERE kind in ('forecast','flash')")
    }
    for row in docs:
        raw = original(row)
        if not raw:
            continue
        path, ref = raw
        content = cached(path, ref, engine, recheck)
        evidence = content["evidence"]
        state = evidence_state(
            row,
            content,
            facts.get((row["code"], row["period"], row["date"], row["kind"])),
        )
        insert(
            db,
            "documents",
            {
                "id": row["id"],
                "file": str(path.relative_to(ROOT)),
                "sha": ref["sha256"],
                "observed": ref["observed"],
                "pages": content["total"],
                "parsed": len(content["pages"]),
                "body": "\f".join(content["pages"]),
                "state": state,
                "low": cents(evidence["low"], evidence["unit"]) if evidence else None,
                "high": cents(evidence["high"], evidence["unit"]) if evidence else None,
                "unit": evidence["unit"] if evidence else None,
                "evidence": encode(evidence) if evidence else None,
                "text_sha": content["checksum"],
            },
        )


def has_extension():
    return any((RAW / "extension").glob("*/complete.json"))


def panels():
    """Only include a historical year after its pagination and PDFs have finished."""
    groups = {"research": design()["cases"]}
    if has_extension():
        groups["extension"] = extra_cases()
    completed = [load(p) for p in (RAW / "history").glob("*/complete.json")]
    if completed:
        groups["history"] = [
            row
            for row in past_cases()
            if any(c["start"] <= row["date"] <= c["end"] for c in completed)
        ]
    keys = [c["id"] for samples in groups.values() for c in samples]
    checked(len(set(keys)) == len(keys), "研究样本重叠")
    return groups


def add_analysts(db, recheck=False):
    from surprise.consensus import candidate
    from surprise.paper_check import reconcile_report

    checked(sha(REVIEW) == REVIEW_SHA, "研报逐页复核表已变更")
    refs = load(REVIEW)
    attachment = HOME / "extra_review.json"
    checked(
        sha(attachment)
        == "468ea2b4508bf013947acd85f629cf9a028b4c61c146b5caa865e8fb80b61fd0",
        "扩展复核表已变化",
    )
    additions = load(attachment) if has_extension() else {}
    reports = defaultdict(dict)
    groups = panels()
    extra = groups.get("extension", []) + groups.get("history", [])
    outside = {c["id"] for c in extra}
    earlier = {c["id"] for c in groups.get("history", [])}
    for family, cases in groups.items():
        keys = {case["id"]: case for case in cases}
        covered = set()
        for meta, rows in pages(family):
            add_page(db, meta)
            event_id = meta["path"].split("/")[-1].split("-")[0]
            checked(event_id in keys, "超出预定义的机构样本")
            query = meta["query"]
            checked(
                query["code"] == keys[event_id]["code"]
                and (query["beginTime"], query["endTime"]) == dates(keys[event_id]),
                "研报查询年份或代码不一致",
            )
            covered.add(event_id)
            for i, row in enumerate(rows):
                reports[event_id].setdefault(row["infoCode"], (row, i, meta["key"]))
        checked(covered == set(keys), "机构样本缺少完整的快照")
    used = set()
    for case in design()["cases"] + extra:
        entries = reports[case["id"]]
        chosen = {v["infoCode"] for v in select(case, [v[0] for v in entries.values()])}
        for paper, (r, i, key) in entries.items():
            a, b = dates(case)
            checked(
                r["stockCode"] == case["code"] and a <= r["publishDate"][:10] <= b,
                "券商报告时间或标的错误",
            )
            data = {
                "event_id": case["id"],
                "report_id": paper,
                "source": key,
                "offset": i,
                "code": case["code"],
                "period": case["period"],
                "firm": r["orgName"],
                "firm_id": str(r["orgCode"]),
                "published": day(r["publishDate"][:10]),
                "url": paper_url(paper),
                "selected": int(paper in chosen),
            }
            if paper in chosen and case["id"] in outside:
                result = candidate(paper, case["code"], case["period"], recheck)
                if paper[2:10] > r["publishDate"][:10].replace("-", ""):
                    result.update(
                        profit=None, amount=None, reason="研报文件日期晚于列表发布日期"
                    )
                elif case["id"] in earlier:
                    result = reconcile_report(
                        BROKERS / (paper + ".pdf"),
                        case["code"],
                        r.get("stockName"),
                        case["period"],
                        result,
                    )
                if paper in additions:
                    checked(result.get("profit") is None, "自动与逐页复核清单发生重叠")
                    ref = additions[paper]
                    value = review(case, r, ref)
                    result = {**result, **ref, "profit": value}
                    used.add(paper)
                for k in (
                    "page",
                    "method",
                    "amount",
                    "unit",
                    "reason",
                    "sha",
                    "observed",
                    "profit",
                ):
                    data[k] = result.get(k)
            elif paper in chosen:
                ref = refs[paper]
                value = review(case, r, ref)
                used.add(paper)
                data.update(
                    {
                        k: ref[k]
                        for k in [
                            "page",
                            "method",
                            "amount",
                            "unit",
                            "reason",
                            "sha256",
                        ]
                    }
                )
                data["sha"] = data.pop("sha256")
                data.update(
                    profit=value, observed=load(BROKERS / (paper + ".json"))["observed"]
                )
            insert(db, "analyst_reports", data)
    checked(used == set(refs) | set(additions), "研报复核表与固定的样本面板不匹配")


def populate(db, recheck=False):
    initialize(db)
    for family, formatter, table in [
        *((family, figures, "facts") for family in financial_sources()),
        ("catalog", notices, "filing_versions"),
    ]:
        for record, rows in pages(family):
            add_page(db, record)
            for row in formatter(record, rows):
                insert(db, table, row)
    engine = engine_sha()
    add_samples(db, engine)
    add_documents(db, engine, recheck)
    add_analysts(db, recheck)
    checked(not db.execute("PRAGMA foreign_key_check").fetchall(), "孤立数据")
    db.commit()


def search(
    db, code=None, as_of=None, text=None, seen_by=None, kind=None, limit=20, period=None
):
    """Announcement-day replay; optionally require contemporaneous local receipt as well."""
    checked(1 <= limit <= 500, "查询数量需在 1 至 500 间")
    params = {
        "as_of": day(as_of or "9999-12-31"),
        "seen": day(seen_by or "9999-12-31"),
        "limit": limit,
    }
    conditions = ["a.recency=1"]
    if code:
        checked(re.fullmatch("[036][0-9]{5}", code), "需要六位 A 股代码")
        conditions.append("a.code=:code")
        params["code"] = code
    if period:
        conditions.append("a.period=:period")
        params["period"] = day(period)
    if kind == "annual":
        # This endpoint returns only what is printed in the original. A vendor
        # restatement belongs to the separate retrospective inspect command.
        conditions = conditions[1:] + [
            "a.date<=:as_of",
            "substr(p.observed,1,10)<=:seen",
        ]
        if text:
            conditions.append("""(instr(a.title,:word)>0 OR instr(e.name,:word)>0
             OR (substr(a.observed,1,10)<=:seen AND instr(a.fragment,:word)>0))""")
            params["word"] = text
        return query(
            db,
            """SELECT a.date,a.code,e.name,a.period,'annual' AS kind,a.id,
            a.title,a.url,p.observed AS indexed,
            CASE WHEN substr(a.observed,1,10)<=:seen THEN a.file END AS file,
            CASE WHEN substr(a.observed,1,10)<=:seen THEN a.sha END AS sha,
            CASE WHEN substr(a.observed,1,10)<=:seen THEN a.page END AS page,
            CASE WHEN substr(a.observed,1,10)<=:seen THEN a.profit END AS profit_fen,
            CASE WHEN substr(a.observed,1,10)<=:seen THEN a.fragment END AS excerpt
            FROM annual_summaries a JOIN pages p ON a.source=p.key
            LEFT JOIN events e ON a.code=e.code AND a.period=e.period AND e.mode='analyst'
            WHERE """
            + " AND ".join(conditions)
            + " ORDER BY a.date DESC,a.id DESC LIMIT :limit",
            params,
        )
    if kind:
        conditions.append("a.kind=:kind")
        params["kind"] = kind
    if text:
        conditions.append(
            "(instr(a.title,:word)>0 OR instr(a.name,:word)>0 OR instr(replace(d.body,char(10),''),:word)>0)"
        )
        params["word"] = text
    sql = (
        """
    WITH dated AS (
      SELECT *, row_number() OVER(PARTITION BY id ORDER BY observed DESC,seq DESC) recency
      FROM announcement_history WHERE known_day<=:as_of AND substr(observed,1,10)<=:seen
    )
    SELECT a.date,a.code,a.name,a.period,a.kind,a.id,a.title,a.url,a.observed,a.published_at,
           d.state,d.sha,d.file,(SELECT min(v.effective_day) FROM revisions v
             JOIN dated b ON v.replacement_id=b.id AND b.recency=1
             WHERE v.original_id=a.id AND v.effective_day<=:as_of) replaced_on
    FROM dated a LEFT JOIN documents d ON d.id=a.id AND substr(d.observed,1,10)<=:seen
    WHERE """
        + " AND ".join(conditions)
        + " ORDER BY a.date DESC,a.id DESC LIMIT :limit"
    )
    return query(db, sql, params)


def fact_as_of(db, code, period, kind, as_of, seen_by=None):
    """Null later observations are a withdrawal, not a reason to resurrect a superseded value."""
    checked(re.fullmatch("[036][0-9]{5}", code), "需要六位 A 股代码")
    rows = query(
        db,
        """SELECT * FROM fact_history WHERE code=? AND period=? AND kind=?
        AND coalesce(known_day,max(date,substr(observed,1,10)))<=? AND substr(observed,1,10)<=?
        ORDER BY observed DESC,seq DESC LIMIT 1""",
        (code, day(period), kind, day(as_of), day(seen_by or "9999-12-31")),
    )
    return rows[0] if rows and rows[0]["known_day"] else None


def inventory(db):
    return {
        table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in [
            "pages",
            "facts",
            "financial",
            "filing_versions",
            "filings",
            "documents",
            "analyst_reports",
            "annual_summaries",
            "driver_evidence",
            "revisions",
            "extractions",
            "events",
            "outcomes",
            "settlements",
            "forward_book",
            "forward_updates",
            "event_context",
        ]
    }
