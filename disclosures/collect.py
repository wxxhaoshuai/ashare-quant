"""Read only individually identified public CNInfo filings, never execute document contents."""

import re
import subprocess
import time
from datetime import date, datetime

from disclosures import CACHE, HOME
from growth.design import load
from ingest import SHANGHAI, sha, write_json
from reconcile import checked


def source(record):
    day, ident = record["date"], record["id"]
    checked(
        date.fromisoformat(day).isoformat() == day and re.fullmatch("[0-9]{10}", ident),
        "invalid CNInfo document key",
    )
    return f"https://static.cninfo.com.cn/finalpage/{day}/{ident}.PDF"


def samples():
    rows = load(HOME / "samples.json")
    checked(len(rows) == len({r["id"] for r in rows}), "duplicate source")
    return rows


def collect(row, online=False):
    url = source(row)
    stem = CACHE / row["id"]
    path, receipt = stem.with_suffix(".pdf"), stem.with_suffix(".json")
    if not receipt.is_file() and online:
        CACHE.mkdir(exist_ok=True, parents=True)
        checked(not path.exists(), "unregistered file already exists")
        time.sleep(0.45)
        raw = subprocess.check_output(
            [
                "curl",
                "-q",
                "--proto",
                "=https",
                "-fsS",
                "--max-time",
                "35",
                "--max-filesize",
                "16777216",
                "--retry",
                "1",
                url,
            ]
        )
        checked(raw.startswith(b"%PDF-") and b"%%EOF" in raw[-4096:], "not a complete PDF")
        with path.open("xb") as f:
            f.write(raw)
        write_json(
            receipt,
            {
                "url": url,
                "sha256": sha(path),
                "observed": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            },
        )
    ref = load(receipt)
    checked(ref["url"] == url and sha(path) == ref["sha256"], "original PDF changed")
    return path, ref


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for r in samples():
        pdf, _ = collect(r, args.fetch)
        print(pdf.name, pdf.stat().st_size, flush=True)
