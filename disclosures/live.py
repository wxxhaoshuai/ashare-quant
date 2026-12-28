"""Preserve the three evaluation inputs. New filings keep numeric comma groups intact."""

import hashlib
import re
from datetime import datetime

from disclosures import OUT, select
from disclosures.batch import MANUAL, batches
from disclosures.evidence import ACCOUNT, NUMBER, amount, identity, period
from disclosures.infer import call, clean, data_bytes
from disclosures.validate import assess, suppress
from ingest import SHANGHAI, write_json
from reconcile import checked


def clauses(text):
    for line in re.split(r"[。;]|(?<![0-9]),|,(?![0-9]{3}(?:[,.万亿]|$))", text):
        if re.search(r"\d(?:万元|亿元)", line) and len(line) <= 145:
            yield line


def direct_amount(page, expected):
    """Allow an amount immediately after the named account. Require an explicit year and a unique value."""
    if expected is None:
        return None
    hits = []
    pattern = re.compile(
        rf"(?P<label>{ACCOUNT})(?P<cell>{NUMBER}(?:万元|亿元)(?:(?:至|到|–|~|—){NUMBER}(?:万元|亿元))?)$"
    )
    for phrase in clauses(clean(page)):
        found = pattern.search(phrase)
        if not found:
            continue
        prefix = phrase[: found.start()]
        if (
            period(prefix) != expected
            or "预计" not in prefix
            or re.search(
                "上年同期|扣非|扣除|修正|增长|增加|亏损|减少|调整|更正", prefix
            )
        ):
            continue
        if parsed := amount(found["cell"], found["label"]):
            hits.append(parsed)
    if (
        len(
            {
                (
                    item["low"],
                    item["high"],
                    item["unit"],
                    item["account"],
                    item["point"],
                )
                for item in hits
            }
        )
        != 1
    ):
        return None
    return {**hits[0], "layout": "正文"}


def manual_review(result):
    pending = {
        r["id"]: i
        for i, r in enumerate(result["rows"])
        if r["group"] == MANUAL
        and not r["truncated"]
        and r["kind"] == "forecast"
        and r["evidence"] is None
        and r["status"] == "blocked"
    }
    if not pending:
        return
    for group, docs, rec, _ in batches():
        if group != MANUAL:
            continue
        for d, a in zip(docs, rec["answers"], strict=True):
            if d["id"] not in pending:
                continue
            ident = identity(d["pages"][0])
            if ref := direct_amount(d["pages"][0], ident["period"]):
                result["rows"][pending[d["id"]]] = assess(d, a, group, ident, ref)
    suppress(result["rows"])


def current_choices(doc):
    prompt, (options, quotes) = select.choices(doc)
    if any(v[0] != "原文" for v in options.values()):
        return prompt, (options, quotes)
    text = clean(doc["pages"][0])
    raw = sorted(
        list(clauses(text))[:24],
        key=lambda phrase: hashlib.sha256(
            (doc["id"] + "|原文||" + phrase).encode()
        ).digest(),
    )
    items = {f"M{i:02d}": ["原文", "", piece] for i, piece in enumerate(raw, 1)}
    money = "\n".join(f"{k} {' '.join(row)}" for k, row in items.items())
    body = (
        "金额备选\n"
        + money
        + "\n原因备选\n"
        + "\n".join(f"{k} {text}" for k, (_, text) in quotes.items())
    )
    checked(
        len(body) <= 6500 and "<|" not in body and "|>" not in body,
        "unsafe or too long",
    )
    return {"id": doc["id"], "body": body}, (items, quotes)


def groups():
    for group, docs, raw, _ in batches():
        prepare = current_choices if group == MANUAL else select.choices
        items = [
            prepare(d)
            for d in docs
            if identity(d["pages"][0])["kind"] == "forecast" and not d["truncated"]
        ]
        if not items:
            continue
        inputs = [x[0] for x in items]
        path = (
            OUT / "choices" / (hashlib.sha256(data_bytes(inputs)).hexdigest() + ".json")
        )
        yield group, inputs, [x[1] for x in items], path, raw


def run(deploy=False):
    for group, inputs, _, path, raw in groups():
        if not path.exists():
            rec = call(inputs, deploy, select.program())
            deploy = False
            stamp = datetime.now(SHANGHAI).strftime("%Y%m%d-%H%M%S%f")
            write_json(OUT / f"choice-{stamp}.json", rec)
            write_json(path, rec)
        rec = select.read(inputs, path, raw)
        print(
            group, len(inputs), "份，选证据模式", rec["reserved_mib"], "MiB", flush=True
        )
