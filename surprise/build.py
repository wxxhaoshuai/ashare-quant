"""Atomic offline build. Replays never contact a website, pay a provider or load an accelerator."""

import os
import sqlite3
import tempfile
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from disclosures import CACHE
from disclosures import HOME as DISCLOSURES
from disclosures.infer import clean
from growth.design import load
from ingest import DATA, ROOT, sha, write_json
from reconcile import checked
from surprise import DB, HOME, OUT, STORE, fingerprint
from surprise.annual_result import compare_originals
from surprise.archive import RAW
from surprise.context import annotate
from surprise.database import connect, encode, inventory, populate
from surprise.evaluate import evaluate
from surprise.events import build_events
from surprise.forward import SEALED, replay
from surprise.handcheck import web_trial
from surprise.reading import REVIEW_DIR, install
from surprise.settle import settle
from surprise.study import study
from surprise.tracker import update_frozen

RECORD = OUT / "snapshot.json"
PUBLICATION = OUT / "exports.json"


def inputs():
    paths = [
        DATA / "universe.json",
        ROOT / "artifacts/regime/completed.json",
        ROOT / "artifacts/rotation/completed.json",
        *RAW.glob("*/*/complete.json"),
        *SEALED.glob("*.json"),
        *REVIEW_DIR.glob("*.json"),
        *OUT.glob("qwen8b.json"),
        *OUT.glob("annual/part-*.json"),
        *OUT.glob("earlier/part-*.json"),
        *OUT.glob("cloud/*/*.json"),
        *HOME.glob("*.json"),
        *HOME.glob("*.py"),
        *DISCLOSURES.glob("*labels.json"),
        HOME / "schema.sql",
        HOME / "requirements.txt",
    ]
    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in sorted(paths)
        if p.name not in {"cli.py", "report.py"}
    }


def receipt_inventory():
    """Keep the published edition distinct from newly downloaded originals.

    A manifest hashes each small source receipt. The PDF itself is read and
    checked against that receipt when populating or replaying the database.
    """
    result = {}
    for folder, pattern in (
        (CACHE, "[0-9]*.json"),
        (STORE / "pdf", "[0-9]*.json"),
        (STORE / "annual_pdf", "[0-9]*.json"),
        (STORE / "broker_pdf", "AP*.json"),
    ):
        receipts = [(p.name, sha(p)) for p in sorted(folder.glob(pattern))]
        result[str(folder.relative_to(ROOT))] = {
            "n": len(receipts),
            "sha256": fingerprint(receipts),
        }
    return result


def fingerprint_tables(db):
    tables = [
        v[0]
        for v in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
    ]
    result = {}
    for table in tables:
        h = sha256()
        for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid"):
            h.update(encode(list(row)).encode())
            h.update(b"\n")
        result[table] = h.hexdigest()
    return result


def integrity(db):
    checked(
        db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "公告库结构损坏"
    )
    checked(not db.execute("PRAGMA foreign_key_check").fetchall(), "公告库外键异常")
    checked(
        not db.execute("""SELECT 1 FROM events e LEFT JOIN documents d USING(id)
        WHERE e.mode IN ('flash','statistical') AND
           (d.state IS NULL OR d.state!='双源相符' OR d.low!=e.low OR d.high!=e.high) LIMIT 1""").fetchone(),
        "事件与原始 PDF 不一致",
    )
    checked(
        not db.execute("""SELECT 1 FROM events WHERE mode IN ('flash','statistical')
        GROUP BY code,period HAVING count(*)>1 LIMIT 1""").fetchone(),
        "同一报告期首发事件重复",
    )
    checked(
        not db.execute("""SELECT 1 FROM events e WHERE trading_allowed<>0 OR
        (eligible AND (cutoff>=date OR direction='unknown')) LIMIT 1""").fetchone(),
        "事件时间错误",
    )
    checked(
        not db.execute("""SELECT 1 FROM outcomes o JOIN events e ON e.key=o.event_key
        WHERE o.entry<=e.date OR e.member=0 OR e.eligible=0 LIMIT 1""").fetchone(),
        "事件观察窗口错误",
    )
    checked(
        not db.execute("""SELECT 1 FROM extractions x LEFT JOIN documents d USING(id)
       LEFT JOIN filings a USING(id) WHERE accepted=1 AND
       (x.low IS NOT d.low OR x.high IS NOT d.high OR d.low IS NULL OR x.kind IS NOT 'forecast'
        OR d.state NOT IN ('双源相符','缺少财务对照')
        OR x.unit IS NOT d.unit OR a.kind IS NOT x.kind OR x.code IS NOT a.code OR x.period IS NOT a.period)
       LIMIT 1""").fetchone(),
        "模型金额未通过原文复核",
    )
    checked(
        not db.execute("""SELECT 1 FROM analyst_reports a JOIN events e ON e.id=a.event_id
       WHERE a.profit IS NOT NULL AND e.mode='analyst' AND a.published>e.cutoff LIMIT 1""").fetchone(),
        "出现预测晚于截止时间的研报",
    )
    checked(
        not db.execute("""SELECT 1 FROM event_context c JOIN events e ON c.event_key=e.key
          WHERE c.signal>=e.date OR julianday(e.date)-julianday(c.signal)>14 OR
           c.industry_date>=c.signal OR NOT e.member OR (c.industry_rank IS NOT NULL AND c.industry IS NULL)
          LIMIT 1""").fetchone(),
        "市场环境或行业排名时间异常",
    )
    checked(
        not db.execute("""SELECT 1 FROM events e
          WHERE (e.eligible AND e.mode='analyst' AND
            (SELECT COUNT(DISTINCT a.firm_id) FROM analyst_reports a WHERE a.event_id=e.id
             AND a.selected AND a.profit IS NOT NULL AND a.published<=e.cutoff AND a.period=e.period
             AND a.code=e.code)<3)
          OR (e.eligible AND e.member AND
            (SELECT COUNT(*) FROM outcomes o WHERE o.event_key=e.key AND o.horizon IN (5,20,60))<>3)
          LIMIT 1""").fetchone(),
        "机构数量或行情观察窗口不完整",
    )
    checked(
        not db.execute("""SELECT 1 FROM settlements s JOIN events e ON e.key=s.event_key
          JOIN facts f ON f.source=s.source AND f.offset=s.offset
          WHERE f.kind!='actual' OR f.period!=e.period OR f.code!=e.code OR s.date<=e.date
          OR f.low!=s.actual OR f.date!=s.date OR f.available!=s.available
          OR (s.actual BETWEEN e.low AND e.high)!=s.within_range LIMIT 1""").fetchone(),
        "事后财报与原始记录不一致",
    )
    checked(
        not db.execute("""SELECT 1 FROM forward_updates u JOIN forward_book b USING(code,period)
          LEFT JOIN documents d ON u.id=d.id
          WHERE u.direction!='unknown' AND (u.date<=substr(b.sealed,1,10)
          OR d.state IS NOT '双源相符' OR u.low IS NOT d.low OR u.high IS NOT d.high
          OR substr(d.observed,1,10)>u.known_day OR b.state LIKE '%隔离%') LIMIT 1""").fetchone(),
        "未封存的金额或时间进入前瞻跟踪",
    )
    checked(
        not db.execute("""SELECT 1 FROM annual_summaries WHERE
       (state IN ('金额相同','展示精度内','金额不同') AND
         (feed_day IS NOT date OR profit IS NULL OR feed_profit IS NULL OR radius IS NULL))
       OR (state='金额不同' AND abs(profit-feed_profit)<=radius)
       OR (state='展示精度内' AND (profit=feed_profit OR abs(profit-feed_profit)>radius))
       OR (state='日期不同' AND (feed_day IS NULL OR feed_day=date))
       OR (profit IS NOT NULL AND (file IS NULL OR page IS NULL OR sha IS NULL OR fragment IS NULL))
       LIMIT 1""").fetchone(),
        "年报摘要、金额精度或日期状态不一致",
    )
    for state, body, page, quote in db.execute("""SELECT d.state,d.body,r.page,r.quote
      FROM driver_evidence r JOIN documents d USING(id)"""):
        parts = body.split("\f")
        checked(
            state == "双源相符"
            and 1 <= page <= len(parts)
            and quote in clean(parts[page - 1]),
            "原因摘录与对应原文页不一致",
        )


def compute(path, recheck=False):
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
    source_files = inputs()
    receipts = receipt_inventory()
    cutoff = max(load(p)["end"] for p in RAW.glob("figures/*/complete.json"))
    with closing(sqlite3.connect(path)) as db:
        print("核对原始快照和原件", flush=True)
        populate(db, recheck)
        print("验证模型回执与原文", flush=True)
        scores = evaluate(db)
        scores["web"] = web_trial(db)
        print("滚动估算历史业绩预期", flush=True)
        analysis = build_events(db, cutoff)
        print("按公告后首个交易日收盘计算观察窗口", flush=True)
        windows = study(db)
        analysis["settled"] = settle(db, cutoff)
        analysis["originals"] = compare_originals(db)
        analysis["forward"] = replay(db, cutoff)
        update_frozen(db, cutoff)
        analysis["context"] = annotate(db)
        install(db)
        integrity(db)
        counts = inventory(db)
        counts["predictions"] = db.execute(
            "SELECT count(*) FROM predictions"
        ).fetchone()[0]
        hashes = fingerprint_tables(db)
    checked(source_files == inputs(), "构建期间源文件变化，请重新生成")
    checked(
        receipts == receipt_inventory(),
        "构建期间新增或变更了原件，请在下载完成后重新生成",
    )
    return {
        "schema": 5,
        "as_of": cutoff,
        "inputs": source_files,
        "receipts": receipts,
        "counts": counts,
        "model_checks": scores,
        "analysis": analysis,
        "study": windows,
        "tables": hashes,
    }


def checked_record():
    r = load(RECORD)
    checked(sha(DB) == r["db_sha256"], "数据库发生变化，请先核实原始回执")
    with closing(connect()) as db:
        integrity(db)
    return r


def run(verify=False, recheck=False):
    from surprise.report import render

    if verify:
        old = checked_record()
        checked(old["inputs"] == inputs(), "采集快照或分析程序已变更，需离线重建")
        checked(
            old.get("receipts") == receipt_inventory(), "归档原件清单变化，需离线重建"
        )
    STORE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STORE, prefix="build-") as directory:
        path = Path(directory) / DB.name
        r = compute(path, recheck)
        if verify:
            checked(
                {k: v for k, v in old.items() if k != "db_sha256"} == r,
                "原始回执重建结果不一致",
            )
            with closing(connect()) as published:
                checked(
                    fingerprint_tables(published) == r["tables"],
                    "已保存数据表与独立重建结果不符",
                )
            render(old, verify=True)
            print("第五阶段数据库、逐表摘要、事件、模型和看板核验通过")
            return
        r["db_sha256"] = sha(path)
        with closing(connect(path)) as db:
            from surprise.report import exports

            exports(db, r)
        path.replace(DB)
        write_json(RECORD, r)
        render(r)
        print("公告库", DB)
        print("第五阶段看板", ROOT / "reports/surprise.html")
