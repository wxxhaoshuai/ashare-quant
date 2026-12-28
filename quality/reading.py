"""Check evidence addresses and provenance. Never infer missing model labels."""

import json
import re
from datetime import datetime

from growth.design import load
from ingest import sha
from quality import DRIVERS, HOME, LOCK, READS, RISKS, SCOPES, STRENGTH
from quality.packets import confirm, source
from reconcile import checked
from surprise import now

SEAL = HOME / "reviews.json"


def fnv(text):
    h = 2166136261
    for char in text:
        h = ((h ^ ord(char)) * 16777619) & 0xFFFFFFFF
    return h


def interpret(line, row, original=False):
    pieces = line.split(" ", 3)
    name = row["alias"]
    checked(
        len(pieces) == 4 and pieces[0] == name and len(pieces[1]) == 3,
        "题号或格式不符 " + name,
    )
    driver, strength, risk = pieces[1]
    checked(
        driver in DRIVERS
        and strength in STRENGTH
        and risk in RISKS
        and (strength != "H" or driver in "VPE"),
        "判断代码不符 " + name,
    )
    checked(
        re.fullmatch(r"0|[1-9]\d?(?:,[1-9]\d?){0,2}", pieces[2]), "引用格式不符 " + name
    )
    indices = list(map(int, pieces[2].split(",")))
    notes = pieces[3].split("／")
    checked(
        len(notes) == 2
        and all(
            1 <= len(v) <= 40 and not re.search(r"[<>\x00-\x1f]", v) for v in notes
        ),
        "判断或待核问题不符 " + name,
    )
    if not row["quotes"]:
        checked(indices == [0] and pieces[1] == "UUU", "无依据不能分级 " + name)
        indices = []
    exception = (
        original
        and name == "001"
        and pieces[1:3] == ["VME", "1,2,3"]
        and len(row["quotes"]) == 1
    )
    if exception:
        # The sole sentence contains all three subclauses. Never use a corrected address to add an H.
        checked(
            all(str(i) + "、" in row["quotes"][0]["quote"] for i in range(1, 4)),
            "原句小点缺失",
        )
        indices = [1]
    checked(
        len(set(indices)) == len(indices)
        and all(1 <= i <= len(row["quotes"]) for i in indices),
        "引用越界或重复 " + name,
    )
    return {
        "driver": driver,
        "strength": strength,
        "risk": risk,
        "view": notes[0],
        "question": notes[1],
        "cited": [{"index": i, **row["quotes"][i - 1]} for i in indices],
        "as_returned": pieces[2],
        "address_ok": not exception,
    }


def read(scope, rows, checks):
    from quality.packets import packet
    from surprise import digest

    meta = load(READS / f"{scope}.json")
    checked(
        digest(packet(rows).encode()) == meta.get("corrected", meta["input"]),
        "实际阅读材料不符",
    )
    checked(meta["input"] == checks["sets"][scope]["packet"], "题目指纹不一致")
    lines = (READS / f"{scope}.txt").read_text(encoding="utf-8").splitlines()
    web = scope == "analyst"
    if web:
        raw = " ".join(lines)
        checked(
            len(raw) == meta["length"]
            and fnv(raw) == meta["fnv1a_unicode"] == 2157274454,
            "网页转录有变化",
        )
    checked(len(lines) == len(rows), "答卷不全 " + scope)
    return [
        {
            **row,
            **interpret(line, row, web),
            "audit": meta.get("audit", {}).get(row["alias"]),
        }
        for line, row in zip(lines, rows, strict=True)
    ]


def checked_reads(freeze=False):
    groups, checks = source()
    lock = confirm(checks)
    paths = [LOCK, *[READS / f"{s}.{ext}" for s in SCOPES for ext in ("json", "txt")]]
    hashes = {str(p.relative_to(HOME)): sha(p) for p in paths}
    reviewed = {s: read(s, groups[s], checks) for s in SCOPES}
    if freeze and not SEAL.exists():
        with SEAL.open("x", encoding="utf-8") as f:
            json.dump({"time": now(), "inputs": hashes}, f, indent=2, sort_keys=True)
            f.write("\n")
    seal = load(SEAL)
    checked(
        seal["inputs"] == hashes
        and datetime.fromisoformat(lock["time"])
        <= datetime.fromisoformat(seal["time"]),
        "答卷或题目记录变动",
    )
    return reviewed


if __name__ == "__main__":
    from collections import Counter

    for key, cases in checked_reads(True).items():
        print(key, Counter(c["strength"] for c in cases))
