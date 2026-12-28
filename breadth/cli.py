"""Generate and check the local market breadth dashboard."""

import json
from pathlib import Path

from breadth.indicators import archived, fetch, history
from breadth.study import compare
from evaluation import OUT
from phase_reports import csv_text, html, publish

FOLDER = Path(__file__).parent
RECEIPT = OUT / "breadth/exports.json"


def csv(rows):
    return csv_text([list(rows[0]), *[list(r.values()) for r in rows]])


def command(action):
    if action == "fetch":
        fetch()
    snapshots = archived()
    rows = history()
    summary, accounts, ledger = compare(rows)
    visible = [r for r in rows if r["date"] >= "2017-01-01"]
    view = {"history": visible, "latest": snapshots, "summary": summary}
    public = {
        "observation_only": True,
        "market": snapshots,
        "etf": summary,
        "history_count": len(visible),
    }
    files = {
        "breadth.html": html(FOLDER, view),
        "breadth.json": json.dumps(
            public, ensure_ascii=False, indent=2, allow_nan=False
        )
        + "\n",
        "breadth_daily.csv": csv(visible),
        "breadth_accounts.csv": csv(accounts),
        "breadth_ledger.csv": csv(ledger),
    }
    publish(files, RECEIPT, action == "verify")
    print(
        f"广度核对完成 · {len(visible)} 个交易日 · {len(accounts)} 组账户 · reports/breadth.html"
    )
    if snapshots:
        s = snapshots[-1]
        print(
            f"沪深收盘观测 {s['date']}　上涨 {s['up']}　下跌 {s['down']}　平盘 {s['flat']}　上涨占比 {s['ratio']:.2%}"
        )
