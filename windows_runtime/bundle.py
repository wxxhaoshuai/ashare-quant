"""One runnable Windows copy, using an online SQLite backup, never a raw copy of WAL files."""

import contextlib
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

src = Path.cwd()
sys.path.insert(0, str(src))
from alpha.safeguard import verify_inputs
from flow.archive import FIT_FILES
from forward.clock_cn import iso, now
from forward.journal import LIVE_DB, Journal
from forward.util import read

work = src / "tmp/winpack"
win = src / "windows_runtime"
target = work / "AQWin"
base = target / "bin"
app = base / "app"
preserve = set()


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def place(p, raw):
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists() and p.read_bytes() == raw:
        return
    p.write_bytes(raw)


def put(p):
    f = src / p
    k = f.relative_to(src)
    assert f.is_file() and not f.is_symlink() and ".." not in k.parts
    assert not any(part.startswith(".") for part in k.parts)
    assert f.suffix not in (".sqlite3", ".lock", ".log", ".env", ".pem", ".key")
    body = f.read_bytes()
    if k.as_posix() == "reports/quxian.html":
        # The optional video project is outside the system. Keep this page self-contained.
        body = body.replace(
            '<a href="../../quxian_study/研究看板.html">视频依据</a>'.encode(), b""
        )
    preserve.add(k)
    place(app / k, body)


def gather():
    for part in ["modules", "inputs"]:
        for k in (work / (part + ".txt")).read_text().splitlines():
            if not k.endswith(".sqlite3"):
                put(k)
    for name in FIT_FILES:
        put(name)
    for k in read(src / "alpha/paper_inputs.json"):
        put(k)
    for k in [
        "requirements.txt",
        "ledger.py",
        "experiment.json",
        "adjustments.json",
        "reserved_adjustments.json",
        "conversions.json",
        "alpha/paper_inputs.json",
        "artifacts/quxian/accounts.csv",
        "artifacts/quxian/daily.csv",
        "FORWARD.md",
        "THS.md",
        "SYSTEM_REVIEW.md",
        "ALPHA.md",
        "QUALITY.md",
        "ADAPT.md",
        "PHASE5.md",
        "growth/README.md",
    ]:
        put(k)
    for folder in [
        "alpha",
        "flow",
        "growth",
        "adapt",
        "regime",
        "rotation",
        "quality",
        "p0",
        "surprise",
        "disclosures",
        "market_cycle",
    ]:
        for ext in ["json", "js", "css", "html"]:
            for p in (src / folder).glob("*." + ext):
                put(p)
    for folder in [
        "data/forward",
        "data/market_cycle",
        "artifacts/forward",
        "artifacts/paper_readiness/20261228",
        "artifacts/paper_readiness/20261229",
        "data/next_session/2026-12-29/pdf",
    ]:
        for p in (src / folder).rglob("*"):
            if p.is_file() and p.suffix.lower() in {
                ".json",
                ".parquet",
                ".csv",
                ".bin",
                ".pdf",
                ".xls",
                ".xlsx",
            }:
                put(p)
    for p in (src / "reports").iterdir():
        if (
            p.is_file()
            and p.suffix in (".json", ".csv", ".html", ".md", ".txt", ".png")
            and not p.name.startswith(
                ("run-", "对照-", "普通模拟整理-", "csi300-alternative")
            )
        ):
            put(p)
    for f in ("portable.py", "winbridge.py"):
        place(app / f, (win / f).read_bytes())
        preserve.add(Path(f))
    for p in app.rglob("*"):
        if p.is_file() and p.relative_to(app) not in preserve:
            assert p.name in {
                ".DS_Store",
                "paper.lock",
                "paper.sqlite3",
                "paper.sqlite3-wal",
                "paper.sqlite3-shm",
            }, p


def snapshot():
    dest = app / "data/forward/paper.sqlite3"
    snap = work / "snapshot-temp.sqlite3"
    assert not snap.exists()
    count = verify_inputs()
    with Journal().snapshot() as db, db.reader() as original:
        seq, head = db.head()
        s = db.state()
        when = iso(now())
        assert s["policy"]["paper_only"] and s["daily_close"] == s["confirmed"]["day"]
        assert db.path.resolve() == LIVE_DB.resolve()
        with contextlib.closing(sqlite3.connect(snap)) as copy:
            original.backup(copy)
            assert copy.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert not copy.execute("pragma foreign_key_check").fetchall()
    with Journal(snap).snapshot() as j:
        assert (seq, head) == j.head() and s == j.state()
        replay = j.verify()
        assert replay["max_error_fen"] == 0 and replay["events"] == seq
    snap.replace(dest)
    assert Journal().head() == (seq, head)
    return {
        "created": when,
        "events": seq,
        "head": head,
        "day": s["daily_close"],
        "sealed_inputs": count,
        "paper_only": True,
        "market": read(app / "reports/market_cycle.json")["day"],
        "positions": len({k for b in s["books"].values() for k in b["positions"]}),
        "fills": replay["fills"],
        "database_sha256": sha(dest),
        "points": replay["points"],
        "books": {
            k: {
                "equity": b["equity"],
                "cash": b["cash"],
                "positions": len(b["positions"]),
                "fills": b["fills"],
            }
            for k, b in s["books"].items()
        },
    }


def metadata():
    if "--same-copy" in sys.argv:
        meta = read(base / "snapshot.json")
        meta.pop("protected")
        meta.pop("runtime")
        copy = app / "data/forward/paper.sqlite3"
        assert sha(copy) == meta["database_sha256"]
        assert (
            Journal(copy).head() == Journal().head() == (meta["events"], meta["head"])
        )
    else:
        meta = snapshot()
    print(meta)
    runtime = base / "runtime"
    assert (runtime / "python.exe").is_file()
    meta["runtime"] = {
        p.relative_to(base).as_posix(): sha(p)
        for p in sorted(runtime.rglob("*"))
        if p.is_file() and p.name != ".DS_Store"
    }
    meta["protected"] = {
        f"app/{k.as_posix()}": sha(app / k)
        for k in sorted(preserve)
        if k.parts[0] != "reports"
    }
    place(
        base / "snapshot.json",
        json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=1).encode(),
    )
    cmd = (win / "Start.cmd").read_text().replace("\n", "\r\n").encode("ascii")
    place(target / "Start.cmd", cmd)
    guide = (win / "guide.txt").read_text()
    for key, value in (
        ("SNAP", meta["created"]),
        ("POSITIONS", meta["positions"]),
        ("DAY", meta["day"]),
        ("EVENTS", meta["events"]),
        ("FILLS", meta["fills"]),
    ):
        guide = guide.replace("@" + key + "@", str(value))
    place(target / "使用说明.txt", guide.replace("\n", "\r\n").encode("utf-8-sig"))
    print(
        "Runtime",
        len(meta["runtime"]),
        "Protected inputs",
        len(meta["protected"]),
        "App files",
        len(preserve) + 1,
    )


if __name__ == "__main__":
    gather()
    metadata()
