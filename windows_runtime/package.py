"""Verify the Windows deployment file list and publish a single self-contained ZIP."""

import hashlib
import json
import re
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote

work = Path("tmp/winpack")
folder = work / "AQWin"
app = folder / "bin/app"
manifest = json.loads((folder / "bin/snapshot.json").read_bytes())
final = Path("../AQWin-x64-20261228.zip").resolve()
stage = work / "release.zip"
assert not final.exists()


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


members = {
    "Start.cmd",
    "使用说明.txt",
    "bin/snapshot.json",
    "bin/app/data/forward/paper.sqlite3",
}
for label in ["protected", "runtime"]:
    for k, v in manifest[label].items():
        p = folder / "bin" / k
        assert v == sha(p), p
        members.add("bin/" + k)
for f in (app / "reports").iterdir():
    if f.is_file() and f.name != ".DS_Store":
        members.add(f.relative_to(folder).as_posix())
assert sha(folder / "bin/app/data/forward/paper.sqlite3") == manifest["database_sha256"]
wal = folder / "bin/app/data/forward/paper.sqlite3-wal"
assert not wal.exists() or not wal.stat().st_size


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for k, ref in attrs:
            if (
                k in ("href", "src")
                and ref
                and not ref.startswith(("http:", "https:", "data:", "#", "javascript:"))
            ):
                local = (self.file.parent / unquote(ref.split("#")[0])).resolve()
                assert local.relative_to(folder.resolve()).as_posix() in members, (
                    self.file,
                    ref,
                )


for f in (app / "reports").glob("*.html"):
    parser = Links()
    parser.file = f
    parser.feed(f.read_text())
plan = json.loads((app / "reports/plan_20261229.json").read_bytes())
for row in plan["news"]["rows"]:
    assert (
        "bin/app/" + row["local"] in members
        and sha(app / row["local"]) == row["filehash"]
    )
print(
    "linked CNY reports, all",
    len(plan["news"]["rows"]),
    "filings and full input manifests verified",
)
assert len(members) == len({v.casefold() for v in members})
assert all(
    (
        "/." not in f.replace("/sklearn/.libs/", "/sklearn/libs/")
        and not f.startswith(".")
        and not f.endswith(
            ("-wal", "-shm", ".lock", ".key", ".env", ".log", ".pem", ".pyc")
        )
        and "__pycache__" not in f
        and ".venv" not in f
        and "diagnostic.txt" not in f
    )
    for f in members
)
for name in members:
    p = folder / name
    assert not p.is_symlink() and p.is_file()
    assert len(name) < 175, (len(name), name)
    assert not any(
        PureWindowsPath(a).is_reserved()
        or a.endswith((" ", "."))
        or re.search(r'[:<>"|*?\\]', a)
        for a in name.split("/")
    ), name
    if name.startswith("bin/app/") and p.suffix in (
        ".py",
        ".js",
        ".html",
        ".json",
        ".csv",
        ".txt",
        ".md",
        ".meta",
        ".command",
    ):
        b = p.read_bytes()
        assert not re.search(
            rb"/Users/[^/\s\x22\x27]+/|sk-(?:proj-)?[A-Za-z0-9_-]{36,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
            b,
        ), name
        if name.endswith(".py"):
            compile(b, name, "exec")
print(len(members), "files", max(map(len, members)), "longest path, packing")
with zipfile.ZipFile(
    stage, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
) as out:
    for name in sorted(members):
        p = folder / name
        out.write(p, "AQWin/" + name)
with zipfile.ZipFile(stage) as z:
    assert set(z.namelist()) == {"AQWin/" + k for k in members}
    assert z.testzip() is None
    e = work / "验收 Windows 跨机副本"
    assert not e.exists()
    z.extractall(e)
    print(
        len(members),
        sum(x.file_size for x in z.infolist()),
        stage.stat().st_size,
        sha(stage),
        e,
    )
if "--publish" in sys.argv:
    stage.rename(final)
    print(final)
