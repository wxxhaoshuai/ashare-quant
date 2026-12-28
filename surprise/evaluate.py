"""Field-level model evaluation. No labels in extraction, estimation or historical study."""

import json
import re
from collections import Counter, defaultdict
from decimal import DecimalException

from disclosures import HOME as OLD
from disclosures.batch import MANUAL, NEW, batches
from disclosures.evidence import reason
from disclosures.infer import clean
from disclosures.validate import pair, parse
from growth.design import load
from ingest import sha
from reconcile import checked
from surprise import OUT, cents, fingerprint
from surprise.cloud import MODELS, path_for, prompt, receipt
from surprise.database import insert, query
from surprise.local import LOCAL, check, checkpoint, read_one

# Additional post-test audit. Keep the original clause score alongside this
# measure. A whole quote must occur on a single page in one reasons section.
SECTION = re.compile(
    r"^[一二三四五六七八九十]+、(?:20\d{2}年度?)?(?:本期)?"
    r"(?:业绩(?:变动|变化|预增|预减|预亏|预盈|预降|预损|亏损)|变化)"
    r"(?:的)?(?:主要)?原因(?:说明)?[:。]?$"
)
NEXT_SECTION = re.compile(
    r"^(?:[一二三四五六七八九十]+、|风险提示|特此公告|其他相关说明|备查文件)"
)


def exact_reason(pages, raw):
    """No clause selection, cropping, rewriting, cross-page match or weak fuzzy anchor."""
    if not isinstance(raw, str):
        return None
    quote = clean(raw)
    if not 10 <= len(quote) <= 25 or not re.search(r"[\u4e00-\u9fff]", quote):
        return None
    anchors, matches = [], []
    active = False
    for page, body in enumerate(pages, 1):
        section = ""
        for line in map(clean, body.splitlines()):
            if SECTION.fullmatch(line):
                active = True
                anchors.append(line)
            elif NEXT_SECTION.match(line):
                active = False
            elif active:
                section += line
        if quote in section:
            matches.append(page)
    if len(anchors) != 1 or len(matches) != 1:
        return None
    return {"page": matches[0], "text": quote, "heading": anchors[0]}


def validate_model(text, doc, source):
    base = {
        "id": doc["id"],
        "code": None,
        "kind": None,
        "period": None,
        "low": None,
        "high": None,
        "unit": None,
        "sorted": 0,
        "accepted": 0,
        "quote": None,
        "page": None,
        "problem": "格式不符",
    }
    try:
        pred = parse(text)
        base.update(code=pred["code"], kind=pred["kind"], period=pred["period_end"])
        if source["kind"] != "forecast":
            return {**base, "problem": "更正或非预告，金额隔离"}
        if (
            pred["kind"] != "forecast"
            or pred["code"] != source["code"]
            or pred["period_end"] != source["period"]
        ):
            return {**base, "problem": "标的、类别或报告期不符"}
        if pred["unit"] not in ("万元", "亿元"):
            return {**base, "problem": "单位异常"}
        a, b = pair(pred["low"], pred["high"])
        low, high = sorted((a, b))
        base.update(
            low=cents(low, pred["unit"]),
            high=cents(high, pred["unit"]),
            unit=pred["unit"],
            sorted=int(a > b),
        )
    except (TypeError, ValueError, DecimalException, RecursionError):
        return base
    ref = source["evidence"]
    if (
        doc.get("truncated")
        or not ref
        or source["state"] not in {"双源相符", "缺少财务对照"}
    ):
        return {**base, "problem": "原文或数据源待核"}
    if base["unit"] != ref["unit"] or (low, high) != pair(ref["low"], ref["high"]):
        return {**base, "problem": "与原文的符号、单位或金额不符"}
    quote = reason(doc["pages"], pred["reason_quote"])
    return {
        **base,
        "accepted": 1,
        "problem": None,
        "quote": quote["text"] if quote else None,
        "page": quote["page"] if quote else None,
    }


def score(models, labels, groups):
    report = []
    for (provider, model), rows in models.items():
        counts = Counter(
            documents=0,
            forecasts=0,
            classified=0,
            strict=0,
            correct=0,
            accepted=0,
            wrong_accepted=0,
            quotes=0,
            new_correct=0,
            new_total=0,
        )
        for row in rows:
            if row["id"] not in labels:
                continue
            target = labels[row["id"]]
            code, _, kind = target[:3]
            counts["documents"] += 1
            identity = row["kind"] == kind and row["code"] == code
            counts["classified"] += int(identity)
            if kind != "forecast":
                checked(not row["accepted"], "非预告金额泄露")
                continue
            counts["forecasts"] += 1
            a, b = (cents(value, target[6]) for value in target[4:6])
            correct = (
                identity
                and row["period"] == target[3]
                and row["unit"] == target[6]
                and (row["low"], row["high"]) == (a, b)
            )
            counts["correct"] += int(correct)
            counts["strict"] += int(correct and not row["sorted"])
            counts["accepted"] += row["accepted"]
            counts["quotes"] += int(bool(row["quote"]))
            counts["wrong_accepted"] += int(row["accepted"] and not correct)
            if groups[row["id"]] == NEW:
                counts["new_total"] += 1
                counts["new_correct"] += int(correct)
        checked(not counts["wrong_accepted"], "存在误放行的受测样本，暂停发布")
        report.append(dict(provider=provider, model=model, **counts))
    return report


def evaluate(db):
    source = {
        r["id"]: r
        for r in query(
            db,
            """SELECT a.id,a.kind,a.code,a.period,d.evidence,d.sha,d.state
                      FROM filings a JOIN documents d USING(id)""",
        )
    }
    for s in source.values():
        s["evidence"] = json.loads(s["evidence"]) if s["evidence"] else None
    models = defaultdict(list)
    verified_quotes = Counter()
    names = {}
    docs = []

    def add(doc, answer, provider, model, receipt_sha, observed):
        s = source[doc["id"]]
        checked(
            doc["sha256"] == s["sha"] and doc["id"] == answer.get("id", doc["id"]),
            "输入文档不一致",
        )
        row = validate_model(answer["text"], doc, s)
        if row["accepted"] and names.get(doc["id"], MANUAL) != MANUAL:
            phrase = parse(answer["text"])["reason_quote"]
            verified_quotes[provider, model] += int(
                bool(exact_reason(doc["pages"], phrase))
            )
        insert(
            db,
            "extractions",
            dict(
                **row,
                provider=provider,
                model=model,
                receipt=receipt_sha,
                inputs=fingerprint(prompt(doc)),
                observed=observed,
            ),
        )
        models[provider, model].append(row)

    for group, batch, result, checksum in batches():
        for doc, answer in zip(batch, result["answers"], strict=True):
            if group != MANUAL:
                docs.append(doc)
            elif doc["id"] not in source:
                continue
            names[doc["id"]] = group
            add(doc, answer, "gpu5090", result["model"], checksum, result["finished"])
    resources = {}
    if LOCAL.exists():
        result = check(docs, load(LOCAL))
        checksum = sha(LOCAL)
        checked(
            sha(OUT / "sessions" / (checksum + ".json")) == checksum,
            "8B 模型归档不一致",
        )
        checked(
            result["chunks"] == [sha(checkpoint(d)) for d in docs], "8B 分段摘要被改动"
        )
        for doc, answer in zip(docs, result["answers"], strict=True):
            checked(read_one(doc)["answers"] == [answer], "8B 分段内容不同")
            add(doc, answer, "gpu5090", result["model"], checksum, result["finished"])
        resources[result["model"]] = {
            "reserved_mib": result["reserved_mib"],
            "seconds": round(sum(x["seconds"] for x in result["answers"]), 2),
        }
    for provider in MODELS:
        for doc in docs:
            path = path_for(doc, provider)
            if path.exists():
                entry = receipt(doc, provider)
                add(doc, entry, provider, entry["model"], sha(path), entry["observed"])
    labels = {}
    for fname in ("review_labels.json", "challenge_labels.json", "company_labels.json"):
        labels.update(load(OLD / fname))
    checked(set(labels) == {d["id"] for d in docs}, "对照标签集不完整")
    pinned_scores = score(models, labels, names)
    for summary in pinned_scores:
        summary["full_quotes"] = verified_quotes[summary["provider"], summary["model"]]
    from surprise.annual import EARLIER, FULLYEAR, runs

    def check_group(path):
        independent = []
        for subset, result, checksum in (
            runs(earlier=path == EARLIER) if path.exists() else []
        ):
            for doc, answer in zip(subset, result["answers"], strict=True):
                add(
                    doc,
                    answer,
                    "gpu5090",
                    result["model"],
                    checksum,
                    result["finished"],
                )
                independent.append(models["gpu5090", result["model"]][-1])
        return {
            "n": len(independent),
            "accepted": sum(r["accepted"] for r in independent),
            "quotes": sum(bool(r["quote"]) for r in independent),
        }

    return {
        "scores": pinned_scores,
        "resources": resources,
        "independent": check_group(FULLYEAR),
        "earlier": check_group(EARLIER),
    }
