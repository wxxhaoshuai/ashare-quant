"""Download a bounded set of public CSI 300 announcements for local research."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "announcements"
NOTICE = "https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id="
LATEST = (
    "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/cons/000300cons.xls"
)
# Announcement IDs from the public CSI index-adjustment directory.
IDS = (
    3006324,
    3006227,
    3006137,
    3006000,
    1006022,
    15690,
    15546,
    15471,
    15267,
    15044,
    14796,
    14497,
    14223,
    13888,
    12470,
    11514,
    11429,
    11529,
    11379,
    11859,
    11518,
    12590,
    12583,
    4003,
    3855,
    4272,
    4084,
)


def fetch(url, path):
    if path.is_file():
        return path.read_bytes()
    if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in {
        "www.csindex.com.cn",
        "oss-ch.csindex.com.cn",
    }:
        raise ValueError("unexpected attachment host")
    time.sleep(1)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        subprocess.run(
            [
                "curl",
                "-fsS",
                "--max-time",
                "45",
                "--retry",
                "2",
                "--retry-delay",
                "3",
                "--max-filesize",
                "12000000",
                quote(url, safe=":/%?=&"),
                "-o",
                tmp.name,
            ],
            check=True,
        )
        data = tmp.read()
    if path.suffix == ".json":
        payload = json.loads(data)["data"]
        if str(payload["id"]) != path.stem or "沪深300" not in payload["title"]:
            raise ValueError(f"mismatched notice {path.name}")
    elif not data.startswith((b"PK", bytes.fromhex("D0CF11E0"), b"%PDF")):
        raise ValueError(f"unexpected attachment {path.name}")
    with path.open("xb") as fp:
        fp.write(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", help="new local name for a current official index snapshot, e.g. 2026-12-14"
    )
    parser.add_argument("--ids", type=int, nargs="+", default=IDS)
    parser.add_argument("--attachments", action="store_true")
    args = parser.parse_args()
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    errors = []
    if args.snapshot:
        from datetime import date

        stamp = date.fromisoformat(args.snapshot).isoformat()
        try:
            data = fetch(LATEST, ARCHIVE / f"members-{stamp}.xls")
            print("snapshot", len(data), hashlib.sha256(data).hexdigest(), flush=True)
        except Exception as exc:
            errors.append(str(exc))
    for number in args.ids:
        try:
            data = fetch(NOTICE + str(number), ARCHIVE / f"{number}.json")
            info = json.loads(data)["data"]
            if args.attachments and (number in (12590, 12583, 4003, 3855, 4272) or number in IDS[:11]):
                import lxml.html

                links = lxml.html.fromstring(info["content"]).xpath("//a/@href")
                url = next(u for u in links if u.endswith((".pdf", ".xls", ".xlsx")))
                fetch(url, ARCHIVE / f"{number}{Path(url).suffix}")
            print(number, info["publishDate"], len(data), info["title"], flush=True)
        except Exception as exc:
            errors.append(f"{number}: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
