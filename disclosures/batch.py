"""Explicit, one-shot public PDF ingestion and versioned results. No network during reporting."""

import re
from datetime import datetime

from disclosures import HOME, OUT
from disclosures.collect import collect, samples, source
from disclosures.infer import REPLY, call, confirm, documents
from growth.design import load
from ingest import SHANGHAI, sha, write_json
from reconcile import checked

CHALLENGE = OUT / "challenge.json"
ADDED = OUT / "additions"
BASELINE = "首批"
EXTRA = "扩展"
MANUAL = "另加"
NEW = "新公司"


def groups():
    return {
        BASELINE: (samples(), REPLY),
        EXTRA: (load(HOME / "challenge.json"), CHALLENGE),
        NEW: (load(HOME / "companies.json"), OUT / "companies.json"),
    }


def from_url(url):
    match = re.fullmatch(
        r"https://static\.cninfo\.com\.cn/finalpage/(\d{4}-\d{2}-\d{2})/([0-9]{10})\.PDF",
        url,
    )
    checked(match, "仅支持巨潮资讯 static.cninfo.com.cn 的单份公告 PDF 直链")
    row = dict(zip(("date", "id"), match.groups(), strict=True))
    checked(source(row) == url, "地址无效")
    return row


def fetch(rows):
    for r in rows:
        pdf, _ = collect(r, online=True)
        print(pdf.name, pdf.stat().st_size, flush=True)


def save_batch(rows, dest, deploy=False):
    docs = list(documents(rows))
    if dest.is_file():
        confirm(docs, load(dest))
        print("沿用已保存的模型回执", dest.name)
        return
    result = call(docs, deploy)
    receipt = OUT / (
        "session-" + datetime.now(SHANGHAI).strftime("%Y%m%d-%H%M%S%f") + ".json"
    )
    write_json(receipt, result)
    write_json(dest, result)
    print(
        result["device"], len(rows), "份 PDF", result["reserved_mib"], "MiB", flush=True
    )


def add(url, deploy=False):
    row = from_url(url)
    ident = row["id"]
    checked(
        not any(r["id"] == ident for rows, _ in groups().values() for r in rows),
        "该编号已经在固定评估集内",
    )
    dest = ADDED / f"{row['date']}-{ident}.json"
    fetch([row])
    save_batch([row], dest, deploy)


def batches():
    known = set()
    archive = {sha(f) for f in OUT.glob("session-*.json")}
    baseline = None
    inputs = [
        (key, *v) for key, v in groups().items() if key == BASELINE or v[1].is_file()
    ]
    for f in sorted(ADDED.glob("*.json")):
        date, ident = f.stem.rsplit("-", 1)
        inputs.append((MANUAL, [{"date": date, "id": ident}], f))
    for group, rows, dest in inputs:
        rec = load(dest)
        docs = list(documents(rows))
        confirm(docs, rec)
        if baseline is None:
            baseline = rec
        checked(
            sha(dest) in archive
            and rec["files"] == baseline["files"]
            and len(rec["files"]) == 7
            and rec["dtype"] == "bfloat16"
            and 0
            < rec["allocated_mib"]
            <= rec["reserved_mib"]
            <= rec["limit_mib"]
            == 11264
            and rec["free_before_mib"] >= 15872
            and all(
                0 < a["input_tokens"] <= 6500 and 0 < a["tokens"] <= 224
                for a in rec["answers"]
            ),
            "模型回执与存档或受测版本不一致",
        )
        for d in docs:
            checked(d["id"] not in known, "重复公告")
            known.add(d["id"])
        yield group, docs, rec, sha(dest)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "infer"))
    parser.add_argument("--companies", action="store_true")
    args = parser.parse_args()
    rows, dest = groups()[NEW if args.companies else EXTRA]
    if args.action == "fetch":
        fetch(rows)
    else:
        save_batch(rows, dest)
