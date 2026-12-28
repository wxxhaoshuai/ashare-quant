"""Join independent outputs only for review. Announcements have no edge to the order pipeline."""

import json
from collections import Counter

from disclosures import HOME, OUT
from disclosures.batch import BASELINE, EXTRA, NEW
from disclosures.coverage import companies, link_industries
from disclosures.live import groups, manual_review
from disclosures.select import process, read
from disclosures.validate import KINDS, STATUS, review
from ingest import sha
from phase_reports import csv_text, html, publish, safe_cell
from reconcile import checked


def enrich(result):
    manual_review(result)
    link_industries(result)
    companies(result)
    rows = {r["id"]: r for r in result["rows"]}
    archive = {sha(p) for p in OUT.glob("choice-*.json")}
    result["selection_sessions"] = []
    stats = {key: Counter() for key in result["evaluation"]}
    for group, docs, candidates, path, base in groups():
        if not path.exists():
            continue
        rec = read(docs, path, base)
        checked(sha(path) in archive, "选择模式回执存档已变更")
        result["selection_sessions"].append(
            {
                "group": group,
                "receipt": sha(path),
                "count": len(docs),
                "reserved_mib": rec["reserved_mib"],
                "input_sha256": rec["input_sha256"],
                "worker_sha256": rec["worker_sha256"],
                "finished": rec["finished"],
                "seconds": round(sum(x["seconds"] for x in rec["answers"]), 2),
            }
        )
        for opt, ans in zip(candidates, rec["answers"], strict=True):
            row = rows[ans["id"]]
            selection = process(ans["text"], *opt, row["evidence"])
            row["selection"] = selection
            if group in stats:
                totals = stats[group]
                totals["selected"] += 1
                totals["matches"] += selection["matched"]
                totals["reasons"] += bool(selection["reason"])
    for row in rows.values():
        selection = row.get("selection")
        if row["status"] == "verified" and not (selection and selection["matched"]):
            row.update(
                status="blocked",
                accepted=None,
                note=(
                    "金额与原文相符，第二次推理的条目或方向未通过核对"
                    if selection
                    else "金额初核相符，待完成第二次推理"
                ),
            )
        if row["status"] == "superseded":
            row.pop("selection", None)
        if row["accepted"]:
            checked(
                row["status"] == "verified" and selection and selection["matched"],
                "inconsistent acceptance",
            )
        row["reason"] = (
            (selection and selection["reason"])
            if row["status"] != "superseded"
            else None
        )
        if not row["reason"] and row["quote"]:
            row["reason"] = {**row["quote"], "driver": None}
        row.pop("quote")
        if row.get("selection"):
            row["selection"].pop("reason")
        if row["group"] in stats:
            stats[row["group"]]["joint"] += bool(row["accepted"])
    for k, v in stats.items():
        result["evaluation"][k].update(v)
    result["counts"] = dict(Counter(r["status"] for r in rows.values()))
    result["device"] = result["sessions"][0]["device"]
    result["model"] = result["sessions"][0]["model"]
    result["peak"] = max(
        a["reserved_mib"] for a in result["sessions"] + result["selection_sessions"]
    )
    result["status"] = STATUS
    result["kinds"] = KINDS
    result["fixed"] = dict(
        sum(
            (
                Counter(v)
                for k, v in result["evaluation"].items()
                if k in (BASELINE, EXTRA, NEW)
            ),
            Counter(),
        )
    )
    return result


def sheet(rows):
    yield [
        "公告编号",
        "来源路径日期",
        "采集时间",
        "证券代码",
        "公司",
        "行业",
        "行业快照",
        "类别",
        "报告期",
        "组别",
        "处理",
        "说明",
        "原文归母下限",
        "原文归母上限",
        "原文单位",
        "单点估计",
        "模型原下限",
        "模型原上限",
        "模型单位",
        "端点调序",
        "选行核对",
        "原因主题",
        "证据摘句",
        "证据页码",
        "允许交易",
        "原文链接",
        "PDF SHA256",
    ]
    for r in rows:
        m = r["model"] or {}
        src = r["evidence"] or {}
        q = r["reason"] or {}
        yield [
            r["id"],
            r["date"],
            r["observed"],
            r["code"],
            safe_cell(r["name"]),
            safe_cell(r["industry"]),
            r["industry_date"],
            KINDS[r["kind"]],
            r["period"],
            r["group"],
            STATUS[r["status"]],
            r["note"],
            src.get("low"),
            src.get("high"),
            src.get("unit"),
            src.get("point"),
            m.get("low"),
            m.get("high"),
            m.get("unit"),
            r["reordered"],
            r.get("selection", {}).get("matched"),
            q.get("driver"),
            safe_cell(q.get("text")),
            q.get("page"),
            "否",
            r["url"],
            r["sha256"],
        ]


def describe(r):
    ref = r["evidence"]
    if not ref:
        return "—"
    return (
        ("约 " + ref["low"] if ref["point"] else ref["low"] + " 至 " + ref["high"])
        + " "
        + ref["unit"]
    )


def summary(view):
    n = view["fixed"]
    return (
        f"固定样例 {n['documents']} 份，业绩预告 {n['forecasts']} 份。直接填写金额正确 "
        f"{n['correct']} 份，选原文条目与方向并通过核对 {n.get('matches', 0)} 份。"
        f"两种输出和文档校验均通过 {n['joint']} 份。"
    )


def markdown(view):
    lines = [
        "# 本地公告阅读实验",
        "",
        summary(view),
        "",
        (
            f"{view['device']} · {view['model']} · bfloat16 · 单次峰值预留 {view['peak']:,} MiB。"
            "每批结束即退出，仅发送公开文本或编号候选。未调用云端大模型，未连接券商。"
        ),
        "",
        "| 样例 | 份数 | 类别与代码正确 | 普通预告 | 直接填写且有序 | 允许上下限调序 | 选行与方向核对通过 | 两次均符合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, e in view["evaluation"].items():
        lines.append(
            f"| {name} | {e['documents']} | {e['classified']} | {e['forecasts']} | {e['strict']} | "
            f"{e['correct']} | {e.get('matches', 0)} | {e['joint']} |"
        )
    lines += [
        "",
        "## 如何读结果",
        "",
        "- 归母净利润指归属于母公司股东的净利润。负数表示亏损。单点是公告估计值，不表示已实现的利润。",
        (
            "- 同一模型按两种提示分别读取，两个答案可能同时出错。程序另从表格行列或本期原句核对金额和单位。"
            "模型不接触人工摘录的评估标签。两次一致仍需要人工检查。"
        ),
        (
            "- 出现修正、同时存在同公司同报告期多份预告、字段不足或意见不一致时冻结。非预告跳过。"
            "原因标签只作原文导航，不代表经过验证的因果判断。"
        ),
        (
            "- 样例为定向选择，针对这些版式开发了阅读规则，不能外推到全市场。阅读限有文本层的前 4 页、最多 6500 字符。"
            "数字核对只接受首页当前报告期的明确归母行或原文。"
        ),
        "- 链接日期是存档路径日期，采集时间是本次取得文件时刻，无法证明历史首次公开时刻。全部记录均不进入选股、回测或交易。",
        "",
        "## 逐份核对",
        "",
        "| 原文 | 路径日期 | 公司 | 报告期 | PDF 归母值 | 处理 | 理由 |",
        "|---|---|---|---|---:|---|---|",
    ]
    for r in view["rows"]:
        company = (
            (r["name"] or "未识别")
            .replace("|", "")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("*", r"\*")
        )
        lines.append(
            f"| [{r['id']}]({r['url']}) | {r['date']} | {company} | {r['period'] or '—'} | "
            f"{describe(r)} | {STATUS[r['status']]} | {r['note']} |"
        )
    return "\n".join(lines) + "\n"


def render():
    payload = enrich(review())
    files = {
        "notices.html": html(HOME, payload),
        "notices.md": markdown(payload),
        "notices.json": json.dumps(
            payload, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True
        )
        + "\n",
        "notices.csv": csv_text(sheet(payload["rows"])),
    }
    return files, payload


def reports(verify=False):
    files, payload = render()
    publish(files, OUT / "reports.json", verify)
    return payload
