"""A static, searchable Chinese dashboard. Broker PDFs stay local. No background network."""

import base64
import gzip
import json
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal

from phase_reports import csv_text, html, publish, safe_cell
from surprise import HOME, OUT
from surprise.coverage import audit, mismatch
from surprise.database import connect, query
from surprise.events import DIRECTIONS, MODES
from surprise.handcheck import WEB_ANSWERS, WEB_INFO, material, web_record
from surprise.reading import LIMIT, TERMS, guidance, packet
from surprise.sources import member_files
from surprise.tracker import watchlist

KINDS = {
    "forecast": "业绩预告",
    "correction": "预告修正",
    "flash": "业绩快报",
    "flash_correction": "快报修正",
    "other": "非预告对照",
}


def yuan(n):
    # Keep signed numeric columns numeric. Text from websites still gets spreadsheet escaping.
    return None if n is None else Decimal(n) / 100


def csv_export(headers, rows):
    return csv_text([headers] + [[safe_cell(z) for z in line] for line in rows])


def precise(lo, hi):
    if lo is None or hi is None:
        return None
    return " ～ ".join(f"{yuan(n):,.2f}" for n in dict.fromkeys((lo, hi)))


def bundled_text(db):
    # Non-executable, lazily decompressed by the offline HTML. Preserve page
    # boundaries for same-page quote checks and per-company reading packets.
    records = {
        ident: body
        for ident, body in db.execute(
            "SELECT id,body FROM documents WHERE length(body)>0 ORDER BY id"
        )
        if body.strip()
    }
    data = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
    blob = base64.b64encode(gzip.compress(data, compresslevel=5, mtime=0))
    return len(records), blob.decode("ascii")


def evidence_cards(db, catalogue):
    # This is an audit of the first captured source against the PDF. A mismatch
    # is never fixed by overwriting the original with a later database value.
    facts = {
        (r["code"], r["period"], r["date"], r["kind"]): r
        for r in query(db, "SELECT * FROM financial WHERE kind IN ('forecast','flash')")
    }
    cards = {}
    conflicts = []
    for r in catalogue:
        if not r["file"]:
            continue
        evidence = json.loads(r["evidence"] or "{}")
        row = facts.get((r["code"], r["period"], r["date"], r["kind"]), {})
        first = evidence.get("page")
        last = evidence.get("through_page", first)
        cards[r["id"]] = {
            "page": first if first == last else f"{first}–{last}",
            "cell": evidence.get("cell"),
            "pdf": precise(r["low"], r["high"]),
            "feed": precise(row.get("low"), row.get("high")),
            "known": row.get("known_day"),
            "received": r["downloaded"][:10],
            "sha": r["sha"] if r["state"] == "双源相符" else None,
        }
        if r["state"] == "金额冲突":
            check = mismatch(r, row, evidence)
            cards[r["id"]]["difference"] = check
            conflicts.append(
                [
                    r["id"],
                    r["code"],
                    r["name"],
                    r["date"],
                    r["period"],
                    KINDS[r["kind"]],
                    cards[r["id"]]["page"],
                    evidence.get("cell"),
                    yuan(r["low"]),
                    yuan(r["high"]),
                    yuan(row["low"]),
                    yuan(row["high"]),
                    row["updated"],
                    row["known_day"],
                    "是" if check["late"] else "否",
                    "是" if check["rounding"] else "否",
                    r["downloaded"],
                    r["url"],
                    r["sha"],
                ]
            )
    return cards, conflicts


def exports(db, record):
    catalogue = query(
        db,
        """SELECT a.id,a.date,a.code,a.name,a.kind,a.period,a.title,a.url,a.observed,
                  d.state,d.file,d.sha,d.low,d.high,d.observed AS downloaded,d.evidence,
                  (select min(effective_day) from revisions r where r.original_id=a.id) AS replaced
                  FROM filings a LEFT JOIN documents d USING(id) ORDER BY a.date DESC,a.id DESC""",
    )
    cards, conflicts = evidence_cards(db, catalogue)
    linkage, comparisons = audit(db, catalogue)
    members = member_files(catalogue)
    searchable, text_archive = bundled_text(db)
    index = []
    tracking = watchlist(db)
    sheet, quiz = material(db)
    excerpts = query(
        db,
        """SELECT x.*,a.name,a.code,a.date,a.period,a.url,d.sha
        FROM driver_evidence x JOIN filings a USING(id) JOIN documents d USING(id)
        ORDER BY a.date,x.id,x.rowid""",
    )
    drivers = defaultdict(list)
    for x in excerpts:
        drivers[x["id"]].append(
            {k: x[k] for k in ("tag", "page", "quote", "origin", "observed")}
        )
    annual_rows = query(
        db,
        """SELECT s.*,e.name,e.id AS first_id, f.known_day
        FROM annual_summaries s
        LEFT JOIN events e ON s.code=e.code AND s.period=e.period AND e.mode='analyst'
        LEFT JOIN financial f ON f.code=s.code AND f.period=s.period AND f.kind='actual'
        ORDER BY s.date DESC,s.id""",
    )
    annual = {
        r["code"] + "-" + r["period"]: {
            "id": r["id"],
            "code": r["code"],
            "period": r["period"],
            "name": r["name"],
            "forecast": r["first_id"],
            "date_in_feed": r["feed_day"],
            "known": r["known_day"],
            "title": r["title"],
            "file": r["file"],
            "date": r["date"],
            "page": r["page"],
            "state": r["state"],
            "value": precise(r["profit"], r["profit"]),
            "feed": precise(r["feed_profit"], r["feed_profit"]),
            "text": r["fragment"],
            "standard": r.get("standard"),
            "ext": r["url"].rsplit(".", 1)[-1],
        }
        for r in annual_rows
    }
    for r in catalogue:
        ext = "pdf" if r["url"].endswith(".pdf") else "PDF"
        index.append(
            [
                r["id"],
                r["date"],
                r["code"],
                r["name"],
                r["kind"],
                r["period"],
                r["title"],
                r["state"],
                r["file"],
                ext,
                r["replaced"],
            ]
        )
    papers = query(
        db,
        """SELECT * FROM analyst_reports WHERE selected=1
                   ORDER BY event_id,published DESC,report_id DESC""",
    )
    by_event = defaultdict(list)
    for r in papers:
        by_event[r["event_id"]].append(
            {
                "firm": r["firm"],
                "day": r["published"],
                "id": r["report_id"],
                "page": r["page"],
                "method": r["method"],
                "profit": r["profit"],
                "reason": r["reason"],
                "archive": bool(r["sha"]),
            }
        )
    models = defaultdict(list)
    for r in query(db, "SELECT * FROM extractions ORDER BY id,provider,model"):
        models[r["id"]].append(
            {
                k: r[k]
                for k in (
                    "model",
                    "provider",
                    "low",
                    "high",
                    "unit",
                    "accepted",
                    "quote",
                    "page",
                    "problem",
                    "sorted",
                )
            }
        )
    outcomes = defaultdict(dict)
    for r in query(db, "SELECT * FROM outcomes ORDER BY event_key,horizon"):
        outcomes[r.pop("event_key")][r.pop("horizon")] = r
    cases = query(db, "SELECT * FROM events ORDER BY date DESC,id DESC,mode")
    contexts = {
        x["event_key"]: {k: v for k, v in x.items() if k != "event_key"}
        for x in query(db, "SELECT * FROM event_context")
    }
    settlements = {
        x["event_key"]: {
            k: x[k]
            for k in ("date", "available", "actual", "within_range", "direction")
        }
        for x in query(db, "SELECT * FROM settlements")
    }
    for r in cases:
        data = json.loads(r["details"])
        r["details"] = {
            k: v
            for k, v in data.items()
            if k not in {"source", "actual_source", "reports", "models"}
        }
        r["windows"] = outcomes[r["key"]]
        r["settlement"] = settlements.get(r["key"])
        r["context"] = contexts.get(r["key"])
    proof_counts = Counter(r["state"] or "仅目录" for r in catalogue)
    received = sum(r["sha"] is not None for r in papers)
    history = record["analysis"]["model"]
    study = record["study"]
    score = record["model_checks"]
    _, web = web_record()
    web_rows = []
    for entry in score["web"]["rows"]:
        ident = entry["id"]
        answer = web["answers"][ident]
        proof = entry["proof"] or {}
        web_rows.append(
            [
                ident,
                answer["code"],
                answer["kind"],
                answer["period_end"],
                answer["unit"],
                Decimal(answer["low"]) if answer["low"] is not None else None,
                Decimal(answer["high"]) if answer["high"] is not None else None,
                "通过" if entry["accepted"] else entry["issue"],
                answer["reason_quote"],
                entry["clause"],
                proof.get("heading"),
                proof.get("page"),
                "通过" if proof else ("待核" if entry["accepted"] else "不适用"),
            ]
        )
    analyst = [r for r in cases if r["mode"] == "analyst"]
    count_eligible = sum(r["eligible"] for r in analyst)
    notice_dates = [r["date"] for r in catalogue]
    figures = query(
        db,
        """SELECT kind,count(*) n, sum(updated>date) late,
        sum(low IS NULL OR high IS NULL) missing FROM financial GROUP BY kind""",
    )
    stats = {
        "catalog": len(catalogue),
        "periods": db.execute(
            "SELECT count(distinct period) FROM financial"
        ).fetchone()[0],
        "tickers": db.execute("SELECT count(distinct code) FROM financial").fetchone()[
            0
        ],
        "files": record["counts"]["documents"],
        "searchable": searchable,
        "required": len(members),
        "stored": sum(r["file"] is not None for r in members),
        "first": min(notice_dates),
        "latest": max(notice_dates),
        "finances": record["counts"]["financial"],
        "figures": figures,
        "proof": dict(proof_counts),
        "panel": len(analyst),
        "paired": count_eligible,
        "above": sum(r["direction"] == "above" for r in analyst),
        "reports": record["counts"]["analyst_reports"],
        "selected": len(papers),
        "reports_on_disk": received,
        "usable": sum(r["profit"] is not None for r in papers),
        "revisions": record["counts"]["revisions"],
    }
    view = {
        "version": 5,
        "asof": record["as_of"],
        "stats": stats,
        "coverage": record["analysis"]["coverage"],
        "flash_coverage": record["analysis"]["flash_coverage"],
        "checks": score,
        "settled": record["analysis"]["settled"],
        "forward": record["analysis"].get("forward", []),
        "tracking": tracking,
        "annual": annual,
        "drivers": dict(drivers),
        "linkage": linkage,
        "quiz": {**quiz, "web": web},
        "reading": {"header": guidance(), "terms": TERMS, "limit": LIMIT},
        "originals": record["analysis"]["originals"],
        "context": record["analysis"]["context"],
        "model": {k: v for k, v in history.items() if k != "audits"},
        "brokers": record["analysis"]["broker_verification"],
        "directions": DIRECTIONS,
        "modes": MODES,
        "kinds": KINDS,
        "catalog": index,
        "proofs": cards,
        "papers": dict(by_event),
        "models": dict(models),
        "events": cases,
        "study": {k: v for k, v in study.items() if k != "inputs"},
        "trading_allowed": False,
    }
    case_rows = []
    for r in cases:
        detail = r["details"]
        later = r["settlement"] or {}
        line = [
            r["id"],
            r["date"],
            r["code"],
            r["name"],
            r["period"],
            MODES[r["mode"]],
            r["cutoff"],
            yuan(r["expected"]),
            yuan(r["low"]),
            yuan(r["high"]),
            yuan(r["threshold"]),
            DIRECTIONS[r["direction"]],
            detail.get("count"),
            "是" if r["member"] else "否",
            r["explanation"],
            detail.get("base_period"),
            yuan(detail.get("base")),
            yuan(detail.get("guide_low")),
            yuan(detail.get("guide_high")),
            detail.get("guide_date"),
            detail.get("cohort"),
            "、".join(m["model"] for m in models.get(r["id"], []) if m["accepted"]),
            DIRECTIONS.get(detail.get("baseline_direction")),
            detail.get("replaced_on"),
            later.get("date"),
            later.get("available"),
            yuan(later.get("actual")),
            later.get("within_range"),
            DIRECTIONS.get(later.get("direction")),
            *[
                (r.get("context") or {}).get(k)
                for k in (
                    "signal",
                    "state",
                    "industry_date",
                    "industry",
                    "industry_rank",
                    "ranked",
                )
            ],
        ]
        for n in (5, 20, 60):
            w = r["windows"].get(n, {})
            line.extend(
                [
                    w.get(k)
                    for k in ("entry", "exit", "stock", "market", "excess", "reason")
                ]
            )
        case_rows.append(line)
    columns = [
        "公告编号",
        "事件日期",
        "代码",
        "简称",
        "报告期",
        "比较口径",
        "预期截止日",
        "预期或指引中点_元",
        "披露下限_元",
        "披露上限_元",
        "容差_元",
        "结论",
        "机构数",
        "当时沪深300",
        "未判原因",
        "朴素基线报告期",
        "朴素基线_元",
        "指引下限_元",
        "指引上限_元",
        "指引日期",
        "机构样本组",
        "预告金额通过核验的模型",
        "最近可见同季基线分组",
        "后续版本披露日",
        "财报披露日",
        "财报数值可用日",
        "事后财报归母净利润_元",
        "落在原预告范围",
        "财报对比原预期",
        "公告前最近完整周",
        "当周市场状态",
        "行业分类日",
        "行业",
        "当周行业排名",
        "当周参评行业数",
    ]
    columns.extend(
        f"{n}日_{k}"
        for n in (5, 20, 60)
        for k in ["起日", "止日", "个股", "基准", "差值", "缺失原因"]
    )
    return {
        "surprise.html": html(HOME, view).replace(
            "<!--QUALITY-->",
            '<a href="quality.html">AI 选股检验</a>'
            if (OUT.parent / "quality/completed.json").is_file()
            and (HOME.parent / "reports/quality.html").is_file()
            else "",
            1,
        ).replace("__ARCHIVE__", text_archive, 1),
        "surprise.json": json.dumps(
            view,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n",
        "surprise_events.csv": csv_export(columns, case_rows),
        "surprise_review.txt": packet(db),
        "surprise_coverage.csv": csv_export(
            [
                "证券代码",
                "简称",
                "类别",
                "报告期",
                "财务源披露日",
                "财务源最早可用日",
                "本机采集时间",
                "与公告目录对照",
                "匹配公告编号",
                "同日或同报告期其他编号",
                "相同标题键的核验状态",
                "财务原始页摘要",
                "页内序号_从零开始",
            ],
            [
                [
                    v["code"],
                    v["name"],
                    KINDS[v["kind"]],
                    v["period"],
                    v["date"],
                    v["known"],
                    v["observed"],
                    v["status"],
                    v["ids"],
                    v["other"],
                    v["states"],
                    v["source"],
                    v["offset"],
                ]
                for v in comparisons
            ],
        ),
        "surprise_test.txt": sheet,
        "surprise_chatgpt_web.json": WEB_ANSWERS.read_text(),
        "surprise_chatgpt_run.json": WEB_INFO.read_text(),
        "surprise_chatgpt.csv": csv_export(
            [
                "公告编号",
                "证券代码",
                "读取类别",
                "读取报告期",
                "原始单位",
                "下限",
                "上限",
                "金额核验",
                "网页返回的原因",
                "原规则定位片段",
                "完整引文所在标题",
                "同页页码",
                "整句核验",
            ],
            web_rows,
        ),
        "surprise_reasons.csv": csv_export(
            [
                "公告编号",
                "证券代码",
                "简称",
                "报告期",
                "披露日",
                "分类",
                "原文页码",
                "原文摘录",
                "来源",
                "整理或导入时间",
                "公告链接",
                "公告SHA256",
                "解读SHA256",
            ],
            [
                [
                    r["id"],
                    r["code"],
                    r["name"],
                    r["period"],
                    r["date"],
                    r["tag"],
                    r["page"],
                    r["quote"],
                    r["origin"],
                    r["observed"],
                    r["url"],
                    r["sha"],
                    r["receipt"],
                ]
                for r in excerpts
            ],
        ),
        "surprise_annual.csv": csv_export(
            [
                "证券代码",
                "报告期",
                "年报摘要编号",
                "简称",
                "对应预告编号",
                "摘要披露日",
                "标题",
                "原件核对状态",
                "年报页码",
                "定位原文",
                "原文明确标注会计准则",
                "原始数值",
                "原始单位",
                "原件利润_元",
                "展示舍入半单位_元",
                "财务源披露日",
                "财务源最早可用日",
                "财务源金额_元",
                "原始链接",
                "本地原件",
                "归档时间",
                "摘要SHA256",
            ],
            [
                [
                    r["code"],
                    r["period"],
                    r["id"],
                    r["name"],
                    r["first_id"],
                    r["date"],
                    r["title"],
                    r["state"],
                    r["page"],
                    r["fragment"],
                    r.get("standard"),
                    Decimal(r["amount"]) if r["amount"] else None,
                    r["unit"],
                    yuan(r["profit"]),
                    yuan(r["radius"]),
                    r["feed_day"],
                    r["known_day"],
                    yuan(r["feed_profit"]),
                    r["url"],
                    r["file"],
                    r["observed"],
                    r["sha"],
                ]
                for r in annual_rows
            ],
        ),
        "surprise_forward.csv": csv_export(
            [
                "代码",
                "目标报告期",
                "实际封存时间",
                "特征截止_不含",
                "最新输入可用日",
                "训练结果最晚可用日",
                "训练数",
                "基线报告期",
                "基线归母_元",
                "模型预计归母_元",
                "判定容差_元",
                "核验状态",
                "财报数值可用日",
                "实际归母_元",
                "实际相对预期",
                "原封存SHA256",
            ],
            [
                [
                    r["code"],
                    r["period"],
                    r["sealed"],
                    r["cut"],
                    r["latest_data"],
                    r["last_label"],
                    r["train_n"],
                    r["base_period"],
                    yuan(r["base"]),
                    yuan(r["estimate"]),
                    yuan(r["band"]),
                    r["state"],
                    r["result_day"],
                    yuan(r["actual"]),
                    DIRECTIONS.get(r["direction"]),
                    r["seal_sha"],
                ]
                for r in sorted(tracking, key=lambda v: (v["period"], v["code"]))
            ],
        ),
        "surprise_updates.csv": csv_export(
            [
                "代码",
                "简称",
                "报告期",
                "原封存时间",
                "封存预计归母_元",
                "容差_元",
                "公告编号",
                "首次披露日",
                "类型",
                "最早可核对日",
                "披露下限_元",
                "披露上限_元",
                "初次判断",
                "不能判断的原因",
                "后续修订日",
                "正式财报状态",
                "财报归母_元",
                "财报判断",
            ],
            [
                [
                    r["code"],
                    r["name"],
                    r["period"],
                    r["sealed"],
                    yuan(r["estimate"]),
                    yuan(r["band"]),
                    r["id"],
                    r["date"],
                    KINDS.get(r["kind"]),
                    r["known_day"],
                    yuan(r["low"]),
                    yuan(r["high"]),
                    DIRECTIONS.get(r["first_direction"]),
                    r["reason"],
                    r["revision_on"],
                    r["state"],
                    yuan(r["actual"]),
                    DIRECTIONS.get(r["direction"]),
                ]
                for r in tracking
            ],
        ),
        "surprise_models.csv": csv_export(
            [
                "公告编号",
                "平台",
                "模型",
                "推理时间",
                "模型代码",
                "模型类型",
                "模型报告期",
                "原单位",
                "模型下限_元",
                "模型上限_元",
                "重排上下限",
                "已核实",
                "未核实原因",
                "原文节选",
                "页码",
                "输入摘要",
                "回执摘要",
            ],
            [
                [
                    r["id"],
                    r["provider"],
                    r["model"],
                    r["observed"],
                    r["code"],
                    r["kind"],
                    r["period"],
                    r["unit"],
                    yuan(r["low"]),
                    yuan(r["high"]),
                    r["sorted"],
                    r["accepted"],
                    r["problem"],
                    r["quote"],
                    r["page"],
                    r["inputs"],
                    r["receipt"],
                ]
                for r in query(
                    db, "SELECT * FROM extractions ORDER BY id,provider,model"
                )
            ],
        ),
        "surprise_windows.csv": csv_export(
            [
                "比较口径",
                "财年",
                "方向",
                "交易日",
                "可观察",
                "完整窗口",
                "起始日数",
                "跑赢比例",
                "平均超额",
                "超额中位数",
                "起始日等权超额",
                "逐条剔除后平均超额下限",
                "逐条剔除后平均超额上限",
            ],
            [
                [
                    {
                        **MODES,
                        "verified": "机构预期且 AI 金额通过",
                        "seasonal": "最近同季基线",
                    }[x["mode"]],
                    x.get("year", "合计"),
                    DIRECTIONS[x["direction"]],
                    *[
                        x.get(k)
                        for k in (
                            "horizon",
                            "eligible",
                            "n",
                            "dates",
                            "win",
                            "mean",
                            "median",
                            "date_mean",
                            "omit_min",
                            "omit_max",
                        )
                    ],
                ]
                for x in [*study["summary"], *study.get("by_year", [])]
            ],
        ),
        "surprise_paired.csv": csv_export(
            [
                "比较口径",
                "交易日",
                "共同起始日数",
                "超预期事件",
                "低于预期事件",
                "高组领先天数",
                "高组减低组_同日起点等权",
            ],
            [
                [
                    {
                        **MODES,
                        "verified": "机构预期且 AI 金额通过",
                        "seasonal": "最近同季基线",
                    }[x["mode"]],
                    x["horizon"],
                    x["dates"],
                    x["above"],
                    x["below"],
                    x.get("positive"),
                    x.get("spread"),
                ]
                for x in study.get("paired", [])
            ],
        ),
        "surprise_conflicts.csv": csv_export(
            [
                "公告编号",
                "代码",
                "简称",
                "披露日",
                "报告期",
                "类型",
                "原件页次",
                "定位片段_待核",
                "原件下限_元",
                "原件上限_元",
                "数据源下限_元",
                "数据源上限_元",
                "数据源更新日",
                "数据源最早可用日",
                "财务记录可用日晚于公告日",
                "差异在原件末位舍入范围内",
                "原件下载时间",
                "公告链接",
                "原件SHA256",
            ],
            conflicts,
        ),
        "surprise_catalog.csv": csv_export(
            [
                "公告编号",
                "披露日",
                "代码",
                "简称",
                "类型",
                "报告期线索",
                "标题",
                "原文链接",
                "索引取得时间",
                "原件状态",
                "原件取得时间",
                "本地文件",
                "SHA256",
                "原文下限_元_含待核",
                "原文上限_元_含待核",
                "后续版本日",
            ],
            [
                [
                    r["id"],
                    r["date"],
                    r["code"],
                    r["name"],
                    KINDS[r["kind"]],
                    r["period"],
                    r["title"],
                    r["url"],
                    r["observed"],
                    r["state"] or "仅目录",
                    r["downloaded"],
                    r["file"],
                    r["sha"],
                    yuan(r["low"]),
                    yuan(r["high"]),
                    r["replaced"],
                ]
                for r in catalogue
            ],
        ),
        "surprise_brokers.csv": csv_export(
            [
                "公告编号",
                "代码",
                "报告期",
                "机构",
                "发布日",
                "研报编号",
                "预测归母净利润_元",
                "页码",
                "原始金额",
                "原始单位",
                "复核方式",
                "排除原因",
                "研报原文",
                "SHA256",
            ],
            [
                [
                    r["event_id"],
                    r["code"],
                    r["period"],
                    r["firm"],
                    r["published"],
                    r["report_id"],
                    yuan(r["profit"]),
                    r["page"],
                    r["amount"],
                    r["unit"],
                    r["method"],
                    r["reason"],
                    r["url"],
                    r["sha"],
                ]
                for r in papers
            ],
        ),
        "surprise_estimates.csv": csv_export(
            [
                "代码",
                "目标报告期",
                "特征截止_不含",
                "训练截止_含",
                "末条训练结果可见日",
                "最新输入可见日",
                "训练数",
                "基线报告期",
                "基线归母_元",
                "模型归母_元",
                "事后归母_元",
                "事后结果可见日",
            ],
            [
                [
                    r["code"],
                    r["period"],
                    r["cut"],
                    r["train_cutoff"],
                    r["last_label"],
                    r["latest_data"],
                    r["train_n"],
                    r["base_period"],
                    yuan(r["base"]),
                    yuan(r["estimate"]),
                    yuan(r["actual"]),
                    r["label_day"],
                ]
                for r in query(db, "SELECT * FROM predictions ORDER BY period,code")
            ],
        ),
    }


def render(record, verify=False):
    with closing(connect()) as db:
        return publish(exports(db, record), OUT / "exports.json", verify)
