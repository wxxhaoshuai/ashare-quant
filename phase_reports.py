"""Small helpers for local, self-contained research pages and reproducible UTF-8 exports."""

import csv
import io
import json
from hashlib import sha256

from growth.design import load
from growth.report import atomic
from ingest import ROOT, sha, write_json
from reconcile import checked

REPORTS = ROOT / "reports"


def csv_text(rows):
    f = io.StringIO()
    csv.writer(f, lineterminator="\n").writerows(rows)
    return "\ufeff" + f.getvalue()


def safe_cell(text):
    if text is None or not isinstance(text, str):
        return text
    if text.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + text
    return text


def html(folder, view):
    payload = json.dumps(
        view, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )
    payload = (
        payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    page = (folder / "dashboard.html").read_text()
    checked(
        page.count("__PAYLOAD__") == 1 and page.count("__STYLE__") == 1,
        "missing UI slot",
    )
    return page.replace("__STYLE__", (ROOT / "phase.css").read_text()).replace(
        "__PAYLOAD__", payload
    )


def publish(files, dest, verify):
    receipts = {k: sha256(v.encode()).hexdigest() for k, v in files.items()}
    if verify:
        checked(load(dest) == receipts, "报告内容已变更，请审核后重新生成")
        for name, expected in receipts.items():
            checked(sha(REPORTS / name) == expected, f"{name} 已变更")
    else:
        for name, data in files.items():
            atomic(REPORTS / name, data)
        write_json(dest, receipts)
    return receipts
