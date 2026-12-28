"""Compare model fields to PDF evidence first. Evaluation labels never enter extraction."""

import json
import re
from collections import Counter, defaultdict
from decimal import Decimal

from disclosures import HOME
from disclosures.batch import BASELINE, EXTRA, batches
from disclosures.evidence import evidence, identity, reason
from growth.design import load
from reconcile import checked

FIELDS = {"kind", "code", "period_end", "low", "high", "unit", "reason_quote"}
STATUS = {
    "verified": "金额一致",
    "blocked": "待核对",
    "correction": "更正待审",
    "superseded": "原预告冻结",
    "ignored": "无关跳过",
}
KINDS = {"forecast": "业绩预告", "correction": "修正或更正", "other": "非预告"}


def unique(pairs):
    checked(len(pairs) == len(dict(pairs)), "duplicate JSON key")
    return dict(pairs)


def parse(text):
    checked(isinstance(text, str) and 0 < len(text) <= 4096, "model output length")
    r = json.loads(text, object_pairs_hook=unique)
    checked(
        isinstance(r, dict)
        and set(r) == FIELDS
        and all(v is None or isinstance(v, str) for v in r.values())
        and r["kind"] in KINDS
        and re.fullmatch(r"[036][0-9]{5}", r["code"] or ""),
        "invalid schema or stock code",
    )
    return r


def pair(a, b):
    checked(
        all(
            isinstance(x, str) and re.fullmatch(r"-?[0-9]{1,14}(?:\.[0-9]{1,6})?", x)
            for x in (a, b)
        ),
        "金额格式不合规",
    )
    return Decimal(a), Decimal(b)


def conflict(raw, ref):
    if not ref:
        return "无法唯一定位本期归母净利润，保留原件"
    if raw["unit"] != ref["unit"]:
        return "金额单位不一致"
    try:
        a, b = sorted(pair(raw["low"], raw["high"]))
    except ValueError:
        return "缺少完整的数值上下限"
    lo, hi = pair(ref["low"], ref["high"])
    if (a, b) == (lo, hi):
        return None
    if (a, b) == (-hi, -lo):
        return "盈亏方向相反"
    for n in [10, 100, 1000, 10000, 100000000]:
        if (a * n, b * n) == (lo, hi) or (lo * n, hi * n) == (a, b):
            return f"金额相差 {n:,} 倍"
    return "本期归母金额与原文不一致"


def assess(doc, ans, group, ident, ref):
    row = {
        **{k: doc[k] for k in ("id", "date", "url", "sha256", "observed", "truncated")},
        **ident,
        "group": group,
        "signal_eligible": False,
        "published_at": None,
        "status": "blocked",
        "note": "",
        "evidence": ref if ident["kind"] == "forecast" else None,
        "quote": None,
        "accepted": None,
        "model": None,
        "reordered": False,
        "ignored_fields": False,
    }
    try:
        raw = parse(ans["text"])
    except (TypeError, ValueError, RecursionError):
        raw = None
    if raw:
        row["model"] = {
            "kind": raw["kind"],
            "code": raw["code"],
            "period": raw["period_end"],
        }
        if ident["kind"] != "forecast":
            fields = ["low", "high", "unit", "reason_quote"]
            if ident["kind"] == "other":
                fields.append("period_end")
            row["ignored_fields"] = any(raw[x] is not None for x in fields)
    if ident["kind"] == "correction":
        row.update(status="correction", note="修正文件须核对前后版本，禁用所有模型金额")
    elif not raw or ident["code"] != raw["code"] or ident["kind"] != raw["kind"]:
        row.update(note="格式、公告类型或证券代码校验失败")
    elif ident["kind"] == "other":
        row.update(status="ignored", note="非业绩预告，已丢弃多余字段")
    elif not ident["period"] or ident["period"] != raw["period_end"]:
        row.update(note="无法核实报告期")
    elif doc["truncated"]:
        row.update(note="文本不完整，请核对全文")
    else:
        try:
            a, b = pair(raw["low"], raw["high"])
            if raw["unit"] in ("万元", "亿元"):
                row["model"].update({k: raw[k] for k in ("low", "high", "unit")})
                row["reordered"] = a > b
        except ValueError:
            pass
        row["quote"] = reason(doc["pages"], raw["reason_quote"])
        if problem := conflict(raw, ref):
            row["note"] = problem
        else:
            note = (
                "两端已按从小到大重新排序"
                if row["reordered"]
                else "代码、报告期、符号、单位及金额一致"
            )
            row.update(
                status="verified",
                note=note,
                accepted={k: ref[k] for k in ("low", "high", "unit", "point")},
            )
    return row


def suppress(rows):
    keys = defaultdict(list)
    revisions = set()
    for r in rows:
        if r["kind"] == "forecast":
            keys[r["code"], r["period"]].append(r)
        if r["kind"] == "correction":
            revisions.add((r["code"], r["period"]))
    for (code, period), group in keys.items():
        revised = any(k in (code, None) and p in (period, None) for k, p in revisions)
        if revised or len(group) > 1:
            for row in group:
                row.update(
                    status="superseded",
                    accepted=None,
                    quote=None,
                    note="发现同公司同报告期更正或多份预告，原记录冻结，需核对版本",
                )
    return rows


def score(rows, labels):
    checked({r["id"] for r in rows} == set(labels), "评估集不完整")
    n = Counter()
    for r in rows:
        target = labels[r["id"]]
        code, name, kind = target[:3]
        m = r["model"] or {}
        checked(
            (code, name, kind) == (r["code"], r["name"], r["kind"]), "原文身份复核失败"
        )
        n["documents"] += 1
        n["classified"] += m.get("kind") == kind and m.get("code") == code
        if kind != "other":
            checked(r["period"] == target[3], "原文报告期复核失败")
        if kind != "forecast":
            checked(
                not r["accepted"]
                and r["status"] in {"ignored", "correction", "blocked"},
                "非预告金额泄漏",
            )
            n["stripped"] += r["ignored_fields"]
            continue
        n["forecasts"] += 1
        truth = pair(*target[4:6])
        ref = r["evidence"]
        n["evidence"] += ref is not None
        if ref:
            checked(
                ref["unit"] == target[6] and pair(ref["low"], ref["high"]) == truth,
                "独立校验器取到了错误单元格",
            )
        correct = (
            m.get("code") == code
            and m.get("kind") == kind
            and m.get("period") == target[3]
            and m.get("unit") == target[6]
            and tuple(sorted(pair(m["low"], m["high"]))) == truth
        )
        n["correct"] += correct
        n["strict"] += correct and not r["reordered"]
        n["incorrect_accepted"] += bool(r["accepted"]) and not correct
        n["accepted"] += bool(r["accepted"])
        n["quotes"] += bool(r["quote"])
    checked(n["incorrect_accepted"] == 0, "错误的模型金额通过校验")
    return dict(n)


def review():
    rows, sessions = [], []
    for group, docs, rec, digest in batches():
        sessions.append(
            {
                **{k: v for k, v in rec.items() if k != "answers"},
                "group": group,
                "receipt": digest,
                "count": len(docs),
                "seconds": round(sum(a["seconds"] for a in rec["answers"]), 2),
            }
        )
        for d, ans in zip(docs, rec["answers"], strict=True):
            ident = identity(d["pages"][0])
            rows.append(assess(d, ans, group, ident, evidence(d, ident)))
    rows = suppress(rows)
    checked(
        all(
            (r["status"] == "verified") == bool(r["accepted"])
            and not r["signal_eligible"]
            and r["published_at"] is None
            for r in rows
        ),
        "公告隔离检查失败",
    )
    evaluation = {}
    for group, f in [
        (BASELINE, "review_labels.json"),
        (EXTRA, "challenge_labels.json"),
    ]:
        items = [r for r in rows if r["group"] == group]
        if items:
            evaluation[group] = score(items, load(HOME / f))
    return {
        "rows": sorted(rows, key=lambda r: (r["date"], r["id"]), reverse=True),
        "sessions": sessions,
        "evaluation": evaluation,
        "counts": dict(Counter(r["status"] for r in rows)),
        "simulation_input": False,
    }
