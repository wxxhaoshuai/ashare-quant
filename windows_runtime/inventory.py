"""Collect resources used by the portable distribution, with no writes to the live ledger."""

# ruff: noqa: F401  # Imports are collected for the Windows runtime.
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
OUTPUT = ROOT / "tmp/winpack"
sys.path.insert(0, str(ROOT))
opened = set()


def note(kind, args):
    if kind == "open" and isinstance(args[0], (bytes, str)):
        name = os.path.abspath(os.fsdecode(args[0]))
        if name.startswith(str(ROOT) + os.sep):
            rel = name[len(str(ROOT)) + 1 :]
            if rel.startswith(("artifacts/", "data/", "reports/")):
                opened.add(rel)


sys.addaudithook(note)
import importlib

import tuesday_trial
from alpha.safeguard import verify_inputs
from flow import archive, margin
from forward import (
    cli,
    close_data,
    credit,
    daily,
    doctor,
    prepare,
    report,
    scores,
    server,
)
from forward.clock_cn import iso, now
from forward.journal import Journal
from forward.util import read
from ledger import charges
from market_cycle import cli as market_cli
from market_cycle import report as market_report

assert verify_inputs() == 29
with Journal().snapshot() as snap:
    s = snap.state()
    assert s["policy"]["paper_only"] and s["confirmed"]["day"] == "2026-12-28"
    assert tuesday_trial.definition(s, snap.plan()) == read(tuesday_trial.LOCK)["spec"]
    print(
        iso(now()),
        snap.head(),
        [(k, len(v["positions"]), v["equity"]) for k, v in s["books"].items()],
    )
    cli.status(snap)
    report.overview(snap)
    for kind in report.EXPORTS:
        list(report.csv_chunks(snap, kind))
    assert len(report.page()) > 10000
    cli.verify(snap)

market_report.payload("2026-12-28")
extra = set()
for name, m in list(sys.modules.items()):
    p = getattr(m, "__file__", None)
    if (
        p
        and Path(p).is_relative_to(ROOT)
        and not Path(p)
        .relative_to(ROOT)
        .parts[0]
        .startswith((".", "windows_runtime", "tmp"))
    ):
        extra.add(Path(p).relative_to(ROOT).as_posix())
print(sorted(extra))
(OUTPUT / "modules.txt").write_text("\n".join(sorted(extra)))
market_report.sectors.doc_check()
sources = opened | (
    set((OUTPUT / "traced.txt").read_text().splitlines())
    if (OUTPUT / "traced.txt").exists()
    else set()
)
(OUTPUT / "inputs.txt").write_text("\n".join(sorted(sources)))
print("needed inputs", len(sources))
print(Counter(k.split("/")[0] for k in extra))
