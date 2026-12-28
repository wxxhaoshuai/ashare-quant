"""Isolated SSH worker. Only public document id and text travel to the user-owned GPU."""

import hashlib
import json
import re
import subprocess
import unicodedata
from datetime import datetime

import pdfplumber

from disclosures import HOME, OUT
from disclosures.collect import collect, samples
from ingest import SHANGHAI, write_json
from reconcile import checked

WORKER = HOME / "worker.py"
SSH = [
    "ssh",
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=12",
    "-o",
    "StrictHostKeyChecking=yes",
    "gpu5090",
]
PYTHON = '"$HOME/projects/scond_deploy_20261031/env/bin/python"'
REMOTE = '"$HOME/ashare_quant_announcements/v1"'
REPLY = OUT / "inference.json"
INSTALL = """import hashlib,pathlib,sys
raw=sys.stdin.buffer.read(100000)
key=hashlib.sha256(raw).hexdigest()
if key!=sys.argv[1]: raise ValueError("mismatched worker")
root=pathlib.Path.home()/"ashare_quant_announcements"/"v1"
root.mkdir(mode=0o700,parents=True,exist_ok=True)
p=root/("worker-"+key+".py")
if not p.exists():
    with p.open("xb") as f: f.write(raw)
if p.is_symlink() or p.read_bytes()!=raw: raise ValueError("conflicting worker")
print(key)
"""


def clean(text):
    normalized = unicodedata.normalize("NFKC", text)
    return (
        re.sub(r"[\s\u200b\ufeff]+", "", normalized)
        .replace("<|", "＜｜")
        .replace("|>", "｜＞")
    )


def documents(rows=None):
    for r in samples() if rows is None else rows:
        path, ref = collect(r)
        with pdfplumber.open(path) as pdf:
            checked(0 < len(pdf.pages) <= 150, "unsupported page count")
            pages = []
            for p in pdf.pages[:4]:
                raw = p.extract_text() or ""
                page = "\n".join(
                    clean(line) for line in raw.splitlines() if clean(line)
                )
                pages.append(page)
        body = "\n".join(f"〔第{i + 1}页〕\n{page}" for i, page in enumerate(pages))
        checked(len(body) >= 80, "no readable text, review manually")
        yield {
            **r,
            **ref,
            "pages": pages,
            "body": body[:6500],
            "truncated": len(body) > 6500 or len(pdf.pages) > 4,
        }


def data_bytes(docs):
    return json.dumps(
        [{"id": d["id"], "body": d["body"]} for d in docs],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def call(docs, deploy=False, program=None):
    import shlex

    program = program or WORKER.read_bytes()
    key = hashlib.sha256(program).hexdigest()
    if deploy:
        cmd = "python3 -I -B -c " + shlex.quote(INSTALL) + " " + key
        token = subprocess.check_output([*SSH, cmd], input=program, timeout=50)
        checked(token.decode().strip() == key, "GPU deployment mismatch")
    cmd = f"cd {REMOTE} && {PYTHON} -I -B worker-{key}.py"
    raw = subprocess.check_output([*SSH, cmd], input=data_bytes(docs), timeout=1200)
    result = json.loads(raw)
    result["finished"] = datetime.now(SHANGHAI).isoformat(timespec="seconds")
    confirm(docs, result, program)
    return result


def confirm(docs, result, program=None):
    checked(
        result["worker_sha256"]
        == hashlib.sha256(program or WORKER.read_bytes()).hexdigest()
        and result["input_sha256"] == hashlib.sha256(data_bytes(docs)).hexdigest()
        and result["model"] == "Qwen3-VL-4B-Instruct"
        and "5090" in result["device"]
        and result["reserved_mib"] <= result["limit_mib"]
        and not result["sampling"]
        and [x["id"] for x in result["answers"]] == [d["id"] for d in docs],
        "invalid inference receipt",
    )


def run(deploy=False):
    docs = list(documents())
    result = call(docs, deploy)
    dest = OUT / (
        "session-" + datetime.now(SHANGHAI).strftime("%Y%m%d-%H%M%S%f") + ".json"
    )
    write_json(dest, result)
    write_json(REPLY, result)
    print(
        result["device"],
        result["model"],
        len(result["answers"]),
        "files",
        result["reserved_mib"],
        "MiB reserved",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    run(args.deploy)
