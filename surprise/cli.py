"""Only refresh, fetch, pdfs, cloud, local, annual and earlier may contact another host."""

import json
import re
import sqlite3
import subprocess
from contextlib import closing

from surprise import DB, END, START


def register(commands):
    group = commands.add_parser("surprise", help="五期业绩预期、历史公告库和模型复核")
    actions = group.add_subparsers(dest="action", required=True)
    for key, label in [
        ("status", "显示当前离线快照"),
        ("freeze", "用当日已存快照封存本季度尚未披露的预测，保留首次记录"),
        ("build", "从原始存档重建数据库和看板"),
        ("report", "从已核验数据库重导出看板"),
        ("local", "显式使用 5090 在固定样本上测试 8B"),
        ("annual", "显式使用 5090 复核 2025 年度扩展样本"),
        ("earlier", "显式使用 5090 复核 2021 至 2024 年度扩展样本"),
    ]:
        actions.add_parser(key, help=label)
    extract = actions.add_parser("extract", help="缓存已下载公告的文本和金额")
    extract.add_argument("--scope", choices=["matched", "catalog"], default="matched")
    refresh = actions.add_parser(
        "refresh", help="按上海今天增量更新公告及财务记录并离线重建，不调用大模型"
    )
    refresh.add_argument(
        "--plan", action="store_true", help="只显示本次更新范围，不联网也不修改文件"
    )
    check = actions.add_parser("verify", help="从存档离线复算，比较逐表摘要和所有导出")
    check.add_argument(
        "--deep", action="store_true", help="重新从 PDF 提取原文并复核缓存"
    )
    read = actions.add_parser("fetch", help="手动联网存档公开数据")
    read.add_argument(
        "--source",
        choices=[
            "figures",
            "catalog",
            "research",
            "extension",
            "history",
            "current",
            "statements",
            "statement_days",
        ],
        required=True,
    )
    read.add_argument("--vintage", help="快照批次日期，默认上海今天")
    pdfs = actions.add_parser("pdfs", help="从已存的目录串行获取公开公告原件")
    for p in (read, pdfs):
        p.add_argument(
            "--start", default=START, help="起日，财务源按报告期末日，公告按披露日"
        )
        p.add_argument("--end", default=END, help="止日，含当日")
    pdfs.add_argument(
        "--limit", type=int, default=100, help="按新到旧读取的前 N 份，包含缓存"
    )
    pdfs.add_argument(
        "--scope",
        choices=["matched", "members", "catalog", "statements", "supplement"],
        default="matched",
        help="matched 取可配对预告，members 取成分期公告及有关修订，catalog 取已索引的预告及快报，statements 取机构样本年度报告摘要，supplement 只补查标题不清或重名的摘要",
    )
    cloud = actions.add_parser(
        "cloud", help="手动调用可能计费的模型，只发送固定的公开样本"
    )
    setup = actions.add_parser(
        "configure", help="在 Mac 上配置项目专用 OpenAI 钥匙串，不发送请求"
    )
    flags = setup.add_mutually_exclusive_group()
    flags.add_argument(
        "--check", action="store_true", help="只检查变量和项目钥匙串是否设置"
    )
    flags.add_argument(
        "--from-env",
        action="store_true",
        help="从本终端已有的 OPENAI_API_KEY 保存到项目专用钥匙串",
    )
    cloud.add_argument("--provider", choices=["openai", "claude"], default="openai")
    cloud.add_argument(
        "--plan",
        action="store_true",
        help="仅在本机预览待提交的公开样本和缓存数量，不读取密钥或发送请求",
    )
    cloud.add_argument(
        "--limit", type=int, default=1, help="前 N 份，包含已缓存结果，最多 30 份"
    )
    search = actions.add_parser("search", help="按披露日查公告目录与归档正文")
    search.add_argument(
        "--kind",
        choices=[
            "forecast",
            "correction",
            "flash",
            "flash_correction",
            "other",
            "annual",
        ],
    )
    search.add_argument("--text", help="标题、简称或已归档文本中包含的字词")
    search.add_argument("--limit", type=int, default=20)
    facts = actions.add_parser("facts", help="查询历史时点的财务记录，金额单位为分")
    facts.add_argument("--kind", choices=["forecast", "flash", "actual"], required=True)
    for p in (search, facts):
        p.add_argument("--code", required=p == facts, help="六位股票代码")
        p.add_argument("--period", required=p == facts, help="报告期末日 YYYY-MM-DD")
        p.add_argument(
            "--date", required=p == facts, help="按披露和更新日期回看，含当日"
        )
        p.add_argument("--seen-by", help="额外限制当时已实际取得的本地快照，含当日")
    inspect = actions.add_parser(
        "inspect", help="按公告编号核对机构、模型、理由及事后观察，金额单位为分"
    )
    inspect.add_argument("--id", required=True, help="巨潮公告编号")
    packet = actions.add_parser(
        "packet", help="导出可手动交给 ChatGPT 阅读的公开公告材料"
    )
    packet.add_argument(
        "--id", action="append", help="仅限双源相符的预告或快报，可重复，默认使用示例"
    )
    accept = actions.add_parser(
        "accept-review", help="离线核对并保存从 ChatGPT 手动导回的分类和摘录"
    )
    accept.add_argument("--file", required=True, help="只包含 items 的 JSON 文件路径")


def status():
    from surprise import ROOT
    from surprise.build import RECORD, checked_record, inputs, receipt_inventory

    if not RECORD.exists() or not DB.is_file():
        print("第五阶段尚未建库。准备数据后运行 quant.py surprise build")
        return
    r = checked_record()
    c = r["counts"]
    print(
        f"五期 · 截至 {r['as_of']} · {c['filings']:,} 条公告目录，{c['documents']:,} 份原件，{c['financial']:,} 条财务记录"
    )
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        n, paired, up = db.execute(
            "SELECT COUNT(*), SUM(eligible), SUM(direction='above') FROM events WHERE mode='analyst'"
        ).fetchone()
    print(f"机构预期 · 可判 {paired}/{n}，超预期 {up} · 事后研究，未接券商")
    for x in r["model_checks"]["scores"]:
        print(
            x["model"],
            "预告关键字段一致",
            f"{x['correct']}/{x['forecasts']}",
            "通过原文核对",
            x["accepted"],
        )
    if web := r["model_checks"].get("web"):
        print(
            f"ChatGPT 网页 · 一次提交 {web['documents']} 份，普通预告关键字段 {web['correct']}/{web['forecasts']}，"
            f"同页完整引文 {web['full_quotes']} 条。与 API 单独统计。"
        )
    for item in r["analysis"].get("forward", []):
        print(
            f"前瞻检验 · {item['period']} 已封存 {item['n']} 份，已有后续结果 {item['mature']} 份"
        )
    if c.get("forward_updates"):
        print("前瞻首次披露或待核", c["forward_updates"], "家")
    if c.get("driver_evidence"):
        print("业绩原因 · 同页核对的原文", c["driver_evidence"], "条，仅供阅读")
    audit = r["analysis"].get("originals")
    if audit:
        print(
            f"机构样本与原始年报摘要核对 · 已定位 {audit['read']}/{audit['panel']}，同日金额差异 {audit['changed']}"
        )
    print("五期看板", ROOT / "reports/surprise.html")
    if r["inputs"] != inputs() or r.get("receipts") != receipt_inventory():
        print(
            "程序、快照或归档原件已变化，以上为上一次结果。采集完成后可用 surprise build 重建。"
        )


def lookup(args):
    from surprise.build import checked_record
    from surprise.database import connect, fact_as_of, query, search

    checked_record()
    with closing(connect()) as db:
        if args.action == "search":
            result = search(
                db,
                args.code,
                args.date,
                args.text,
                args.seen_by,
                args.kind,
                args.limit,
                args.period,
            )
        elif args.action == "facts":
            result = fact_as_of(
                db, args.code, args.period, args.kind, args.date, args.seen_by
            )
        else:
            if not re.fullmatch(r"[0-9]{10}", args.id):
                raise ValueError("需要 10 位巨潮公告编号")
            events = query(
                db, "SELECT * FROM events WHERE id=? ORDER BY mode", (args.id,)
            )
            for event in events:
                event["details"] = json.loads(event["details"])
                result = query(
                    db, "SELECT * FROM settlements WHERE event_key=?", (event["key"],)
                )
                event["settlement"] = result[0] if result else None
                context = query(
                    db, "SELECT * FROM event_context WHERE event_key=?", (event["key"],)
                )
                event["context"] = context[0] if context else None
                event["windows"] = query(
                    db,
                    "SELECT * FROM outcomes WHERE event_key=? ORDER BY horizon",
                    (event["key"],),
                )
            versions = query(
                db,
                """SELECT code,name,date,period,kind,title,url,observed,known_day,version
                FROM announcement_history WHERE id=? ORDER BY seq""",
                (args.id,),
            )
            proofs = query(
                db,
                """SELECT id,file,sha,observed,pages,parsed,state,low,high,evidence
                    FROM documents WHERE id=?""",
                (args.id,),
            )
            if proofs and proofs[0]["evidence"]:
                proofs[0]["evidence"] = json.loads(proofs[0]["evidence"])
            annual = query(
                db,
                """SELECT s.* FROM annual_summaries s LEFT JOIN filings a
                ON a.id=? AND a.code=s.code AND a.period=s.period
                WHERE s.id=? OR a.id IS NOT NULL""",
                (args.id, args.id),
            )
            result = {
                "money": "分",
                "filing_versions": versions,
                "original": proofs[0] if proofs else None,
                "revisions": query(
                    db,
                    "SELECT * FROM revisions WHERE original_id=? OR replacement_id=? ORDER BY effective_day",
                    (args.id, args.id),
                ),
                "financial": query(
                    db,
                    """SELECT f.kind,f.period,f.date,f.low,f.high,f.updated,f.vendor_time,f.known_day,f.observed
                    FROM fact_history f JOIN filings a ON a.code=f.code AND a.period=f.period
                    AND a.kind=f.kind AND f.date=a.date WHERE a.id=? ORDER BY f.seq""",
                    (args.id,),
                ),
                "annual_summary": annual[0] if annual else None,
                "drivers": query(
                    db,
                    "SELECT * FROM driver_evidence WHERE id=? ORDER BY rowid",
                    (args.id,),
                ),
                "events": events,
                "reports": query(
                    db,
                    "SELECT * FROM analyst_reports WHERE event_id=? ORDER BY published DESC",
                    (args.id,),
                ),
                "extractions": query(
                    db,
                    "SELECT * FROM extractions WHERE id=? ORDER BY model",
                    (args.id,),
                ),
            }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


def dispatch(args):
    if args.action == "packet":
        from surprise.reading import export_packet

        return export_packet(args.id)
    if args.action == "accept-review":
        from surprise.reading import accept_file

        return accept_file(args.file)
    if args.action == "configure":
        from surprise.credentials import configure

        return configure(args.check, args.from_env)
    if args.action == "refresh":
        from surprise.refresh import refresh

        return refresh(args.plan)
    if args.action == "freeze":
        from surprise.forward import seal

        return seal()
    if args.action == "status":
        return status()
    if args.action == "fetch":
        from surprise.archive import snapshot

        return snapshot(args.source, args.start, args.end, args.vintage)
    if args.action == "pdfs":
        from surprise.pdfs import fetch

        return fetch(args.start, args.end, args.limit, args.scope)
    if args.action == "cloud":
        from surprise.cloud import run, show_plan

        if args.plan:
            return show_plan(args.provider, args.limit)
        return run(args.provider, args.limit)
    if args.action == "local":
        from surprise.local import infer

        r = infer()
        print(r["model"], len(r["answers"]), "份，峰值预留", r["reserved_mib"], "MiB")
        return
    if args.action in ("annual", "earlier"):
        from surprise.annual import infer

        return infer(earlier=args.action == "earlier")
    if args.action == "extract":
        from surprise.extract import prepare

        return prepare(args.scope == "catalog")
    if args.action in ("build", "verify"):
        from surprise.build import run

        return run(verify=args.action == "verify", recheck=getattr(args, "deep", False))
    if args.action == "report":
        from surprise.build import checked_record
        from surprise.report import render

        render(checked_record())
        return
    return lookup(args)


def command(args):
    try:
        dispatch(args)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise SystemExit("外部程序失败或超时，已保留成功的回执") from exc
    except (ValueError, RuntimeError, FileNotFoundError, sqlite3.Error) as exc:
        raise SystemExit(f"第五阶段已停止　{exc}") from exc
