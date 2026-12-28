"""Prospective, manual reading inbox. No external calls and no writes to the forecast book."""

import json
import os
import re
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from growth.design import load
from ingest import ROOT, sha
from quality import OUT
from quality.packets import GUIDE, SAFE, mask, sections
from quality.reading import interpret
from reconcile import checked
from surprise import DB, digest, fingerprint, now
from surprise.build import checked_record
from surprise.database import connect, query
from surprise.events import compare
from surprise.forward import SEALED, validate_seal

INBOX = OUT / "inbox"
LIMIT = 20
LOOKUP = """
SELECT b.code,b.period,b.sealed,b.seal_sha,b.estimate,b.band,
       u.date,u.id,u.known_day,u.low,u.high,a.name,d.sha,d.file,d.body,d.observed
FROM forward_book b
JOIN forward_updates u ON u.code=b.code AND u.period=b.period
JOIN filings a ON a.id=u.id AND a.code=b.code AND a.date=u.date AND a.period=b.period
JOIN documents d ON d.id=a.id
WHERE b.state='等待财报' AND b.result_day IS NULL
  AND u.kind='forecast' AND a.kind='forecast' AND u.reason IS NULL
  AND u.direction='above' AND u.revision_on IS NULL
  AND d.state='双源相符' AND d.low=u.low AND d.high=u.high
  AND u.date>substr(b.sealed,1,10) AND u.known_day>=u.date AND u.known_day<=?
  AND substr(d.observed,1,10)<=u.known_day
  AND NOT EXISTS (SELECT 1 FROM revisions v WHERE v.original_id=u.id AND v.effective_day<=?)
ORDER BY u.known_day,u.id
"""


def verified_pool(db, as_of):
    books = query(
        db,
        "SELECT period,seal_sha,count(*) AS n FROM forward_book GROUP BY period,seal_sha",
    )
    lookup = {}
    for group in books:
        path = SEALED / (group["period"] + ".json")
        checked(
            re.fullmatch(r"\d{4}-\d\d-\d\d", group["period"])
            and sha(path) == group["seal_sha"],
            "原预测封存有变化",
        )
        saved = validate_seal(path)
        checked(len(saved["rows"]) == group["n"], "跟踪名单不完整")
        for x in saved["rows"]:
            lookup[x["code"], x["period"]] = (saved["sealed"], x["estimate"], x["band"])
    ready = []
    for x in query(db, LOOKUP, (as_of, as_of)):
        checked(
            lookup.get((x["code"], x["period"]))
            == (x["sealed"], x["estimate"], x["band"])
            and compare(x["low"], x["high"], x["estimate"]) == ("above", x["band"]),
            "原封存预期不匹配",
        )
        checked(
            SAFE.fullmatch(x["file"])
            and x["file"].endswith("/" + x["id"] + ".pdf")
            and sha(ROOT / x["file"]) == x["sha"],
            "新增原件校验失败",
        )
        x["quotes"] = sections(x.pop("body"))
        ready.append(x)
    return len(lookup), ready


def hide(text, row):
    """Extra masking for new materials. Brand/product clues may still identify a company."""
    value = mask(text, row)
    value = re.sub(r"(?<![\d.])(?:19|20)\d\d(?=半年度|季度|[_]\d)", "某年", value)
    value = re.sub(r"[一二][九零〇][零〇一二三四五六七八九]{2}年", "某年", value)
    value = re.sub(r"(?<![\d.])(?:[036]\d{5}(?![\d.])|HK\.\d{4,5})", "××", value)
    value = re.sub(r"[\u4e00-\u9fff]{2,19}股份有限公司", "某公司", value)
    return value


def packet(rows, as_of, signature):
    checked(
        0 < len(rows) <= LIMIT and len({x["id"] for x in rows}) == len(rows),
        "前瞻包重复或条数无效",
    )
    choices = sorted(rows, key=lambda x: fingerprint(["inbox-v1", x["id"], x["sha"]]))
    batch = [{**row, "alias": f"{i:03}"} for i, row in enumerate(choices, 1)]
    questions = []
    for x in batch:
        excerpt = " ".join(
            f"{i}.{hide(q['quote'], x)}" for i, q in enumerate(x["quotes"], 1)
        )
        questions.append("【" + x["alias"] + "】" + (excerpt or "无可定位原因段"))
    sheet = (
        GUIDE
        + "\nT年为报告年度，T-1年为上一年，序号在每题内从1开始。\n"
        + "\n".join(questions)
    )
    tag = "QF-" + fingerprint(["inbox-v1", as_of, signature, batch, sheet])[:24]
    text = (
        sheet
        + "\n仅依据材料判断，不使用网络、记忆或工具。答卷第一行单独写 "
        + tag
        + "，下一行开始按顺序逐题作答。\n"
    )
    return tag, text, batch


def decode(text, tag, rows):
    lines = text.strip().splitlines()
    checked(len(lines) == len(rows) + 1 and lines[0] == tag, "前瞻批号或答卷条数不匹配")
    parsed = []
    for x, line in zip(rows, lines[1:], strict=True):
        y = interpret(line, x)
        checked(y["address_ok"], "新答卷引用不正确")
        parsed.append(
            {
                "id": x["id"],
                "alias": x["alias"],
                "code": x["code"],
                "period": x["period"],
                "sealed": x["sealed"],
                "pdf_sha": x["sha"],
                "known_day": x["known_day"],
                **y,
            }
        )
    return parsed


def exclusive(dest, content):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(content.encode("utf-8"))
    try:
        os.link(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def json_text(item):
    return (
        json.dumps(
            {"content": item, "sha256": fingerprint(item)},
            sort_keys=True,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def checked_file(path):
    frame = load(path)
    checked(fingerprint(frame["content"]) == frame["sha256"], "本地前瞻记录有变化")
    return frame["content"]


def verify_batch(folder, tag):
    checked(re.fullmatch("QF-[a-f0-9]{24}", tag), "无效的前瞻批号")
    issue = checked_file(folder / f"{tag}.local.json")
    key, material, batch = packet(issue["rows"], issue["as_of"], issue["snapshot"])
    checked(
        tag == key
        and batch == issue["rows"]
        and sha(folder / f"{key}.txt") == digest(material.encode()),
        "阅读材料与本地凭证不一致",
    )
    return issue


def accepted(folder):
    done = set()
    for path in sorted(folder.glob("QF-*.receipt.json")):
        tag = path.name.split(".")[0]
        issue = verify_batch(folder, tag)
        log = checked_file(path)
        checked(
            log["trading_allowed"] is False
            and log["tag"] == tag
            and log["received"][:10] == issue["as_of"]
            and datetime.fromisoformat(issue["created"])
            <= datetime.fromisoformat(log["received"])
            <= datetime.fromisoformat(now())
            and log["items"] == decode(log["raw"], tag, issue["rows"]),
            "前瞻答卷或登记时间无法核对",
        )
        for x in log["items"]:
            key = x["code"], x["period"]
            checked(
                key not in done
                and x["sealed"][:10] < x["known_day"] <= log["received"][:10],
                "同一报告期重复或倒填",
            )
            done.add(key)
    return done


def process(folder, rows, as_of, signature, answer=None):
    """Issue only the next intact batch. Same-day updates invalidate an older packet."""
    today = now()
    done = accepted(folder)
    remaining = [x for x in rows if (x["code"], x["period"]) not in done]
    if not remaining:
        checked(answer is None, "当前没有待核对的批次，不可重复登记")
        return {"pending": 0, "accepted": len(done)}
    checked(as_of == today[:10], "请先手动刷新公告库，以今天的最新快照生成或核对阅读包")
    chunk = remaining[:LIMIT]
    checked(
        all(
            x["sealed"][:10] < x["date"] <= x["known_day"] <= as_of
            and datetime.fromisoformat(x["observed"]) <= datetime.fromisoformat(today)
            for x in chunk
        ),
        "公告尚未可用",
    )
    tag, text, batch = packet(chunk, as_of, signature)
    dest = folder / f"{tag}.txt"
    sidecar = folder / f"{tag}.local.json"
    if answer is None:
        if not sidecar.exists():
            data = {
                "created": today,
                "as_of": as_of,
                "snapshot": signature,
                "rows": batch,
            }
            exclusive(sidecar, json_text(data))
        if not dest.exists():
            exclusive(dest, text)
    checked(
        sidecar.is_file() and dest.is_file(),
        "该批次尚未生成或公告已更新，请先生成当天材料",
    )
    issue = verify_batch(folder, tag)
    if answer is None:
        return {
            "pending": len(remaining),
            "accepted": len(done),
            "file": dest,
            "batch": len(batch),
        }
    checked(
        answer.is_file()
        and answer.suffix.lower() == ".txt"
        and answer.stat().st_size <= 131072,
        "请使用 UTF-8 纯文本答卷，最大 128 KB",
    )
    raw = answer.read_text(encoding="utf-8-sig")
    responses = decode(raw, tag, batch)
    stamp = now()
    checked(
        issue["as_of"] == stamp[:10]
        and datetime.fromisoformat(issue["created"]) <= datetime.fromisoformat(stamp),
        "已跨日或设备时间异常，请更新公告库",
    )
    receipt = folder / f"{tag}.receipt.json"
    record = {
        "tag": tag,
        "received": stamp,
        "items": responses,
        "raw": raw,
        "origin": "手工导入，提供方与模型版本未经独立认证",
        "trading_allowed": False,
    }
    exclusive(receipt, json_text(record))
    count = len(accepted(folder))
    checked(count == len(done) + len(batch), "回读条数不一致")
    return {
        "accepted": count,
        "pending": len(remaining) - len(batch),
        "receipt": receipt,
        "received": stamp,
    }


def run(answer=None):
    record = checked_record()
    with closing(connect()) as db:
        count, ready = verified_pool(db, record["as_of"])
    checked(sha(DB) == record["db_sha256"], "公告库在运行过程中更新")
    report = process(INBOX, ready, record["as_of"], record["db_sha256"], answer)
    print(
        f"公告库 {record['as_of']} · 跟踪 {count} 家次 · 已登记 {report['accepted']} 份 · 当前待读 {report['pending']} 份"
    )
    if "file" in report:
        print(
            "仅下列 txt 是供在线阅读的公开材料，本地凭证不可作为题目上传。",
            report["file"],
        )
    if "receipt" in report:
        print(
            "登记时间",
            report["received"],
            "· 不回填历史，不触发交易",
            report["receipt"],
        )
    return report
