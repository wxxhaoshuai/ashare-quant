"""Local historical PDF originals. Reuse existing, verified public samples where possible."""

import shutil
import time

from disclosures import CACHE
from growth.design import load
from ingest import sha, write_json
from reconcile import checked
from surprise import END, START, STORE, day, digest, now
from surprise.archive import request, save_blob
from surprise.sources import catalogue, member_files, targets

PDFS = STORE / "pdf"


def original(row, online=False):
    ident = row["id"]
    folder = CACHE if (CACHE / f"{ident}.json").is_file() else PDFS
    if row.get("kind") == "annual":
        folder = STORE / "annual_pdf"
    pdf = folder / f"{ident}.pdf"
    meta = folder / f"{ident}.json"
    if not meta.exists():
        if not online:
            return None
        raw = request("filing", {}, pdf=row["url"])
        checked(raw.startswith(b"%PDF-") and b"%%EOF" in raw[-4096:], "公告原件不完整")
        save_blob(raw, pdf)
        write_json(meta, {"url": row["url"], "sha256": digest(raw), "observed": now()})
    ref = load(meta)
    checked(ref["url"] == row["url"] and sha(pdf) == ref["sha256"], "公告原件校验失败")
    return pdf, ref


def fetch(start=START, end=END, limit=100, scope="matched"):
    checked(START <= day(start) <= day(end) and 1 <= limit <= 5000, "日期或数量超界")
    checked(
        scope in ("matched", "members", "catalog", "statements", "supplement"),
        "选取范围错误",
    )
    if scope in ("statements", "supplement"):
        from surprise.statements import download_rows

        rows = download_rows(extra_only=scope == "supplement")
    elif scope == "catalog":
        rows = sorted(catalogue(), key=lambda x: (x["date"], x["id"]), reverse=True)
    elif scope == "members":
        rows = member_files(catalogue())
    else:
        rows = [d for d, _ in targets()]
    entries = [d for d in rows if start <= d["date"] <= end][:limit]
    print(len(entries), "份公告，串行校验或获取", flush=True)
    size, failures, new, added = 0, [], 0, 0
    for i, row in enumerate(entries, 1):
        item = original(row)
        if item is None:
            checked(
                added < 900 * 1024**2 and shutil.disk_usage(STORE).free > 3 * 1024**3,
                "归档已达到单次大小限制或可用空间不足",
            )
            if new or failures:
                # Larger annual summaries are a slower verification pass.
                time.sleep(8.0 if scope in ("statements", "supplement") else 1.0)
            try:
                item = original(row, online=True)
                new += 1
                added += item[0].stat().st_size
            except FileNotFoundError:
                failures.append(row["id"])
                print(row["id"], "404，待复核", flush=True)
                checked(len(failures) <= 15, "缺失原件过多，停止下载")
                continue
        size += item[0].stat().st_size
        if i % 50 == 0 or i == len(entries):
            print(
                i,
                "已新增",
                new,
                "累计 MiB",
                round(size / 1024**2, 1),
                row["date"],
                flush=True,
            )
    print("可用", len(entries) - len(failures), "缺失", len(failures), flush=True)


if __name__ == "__main__":
    import sys

    fetch(sys.argv[1], sys.argv[2], int(sys.argv[3]))
