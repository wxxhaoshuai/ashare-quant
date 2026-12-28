"""Independent SQL account reconstruction, including extensions for suspended old constituents."""

from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa

from adapt import ARMS, BOOKS, MODES, ROOT, SAMPLES
from alpha import ledger_check
from alpha.common import guard, read
from growth.exits import extensions


def quotes(sample):
    cols = ["date", "code", "open", "high", "low", "close"]
    guard(sample in SAMPLES, "账户分段未知")
    name = "dev" if sample == "dev" else "all"
    x = pd.read_parquet(ROOT / f"data/{name}/bars.parquet", columns=cols)
    if sample == "dev":
        x = pd.concat([x, extensions()[cols]], ignore_index=True)
    guard(not x.duplicated(["date", "code"]).any(), "行情日期与股票重复")
    return pa.Table.from_pandas(x, preserve_index=False)


def extract(con, root, sample, arm):
    for field in ("nav", "orders", "distributions", "holdings"):
        files = [str(root / sample / arm / m / (field + ".parquet")) for m in MODES]
        guard(all(Path(f).is_file() for f in files), "账本明细缺失")
        con.read_parquet(files, filename=True).project(
            "*, string_split(filename,'/')[-3] as arm, string_split(filename,'/')[-2] as scenario"
        ).create_view(field, replace=True)
    result = con.execute(ledger_check.SQL)
    names = [c[0] for c in result.description]
    return [dict(zip(names, x, strict=True), sample=sample) for x in result.fetchall()]


def audit(root=BOOKS):
    book = read(root / "summary.json")

    def key(r):
        return (r["sample"], r["arm"], r["scenario"], r.get("key", r.get("trial")))

    all_rows = [*book["accounts"], *book["windows"]]
    expected = {key(r): r for r in all_rows}
    guard(len(expected) == len(all_rows) == 2700, "账户重复或缺失")
    done = set()
    maximum = 0.0
    totals = dict.fromkeys(("days", "orders", "payments", "marks", "fills"), 0)
    # Restrict memory while the unrelated local paper session remains online.
    with duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "1000MB",
            "preserve_insertion_order": False,
        }
    ) as con:
        for sample in SAMPLES:
            raw = quotes(sample)
            con.register("bars", raw)
            for k in ARMS:
                for row in extract(con, root, sample, k):
                    code = key(row)
                    guard(code in expected and code not in done, "未知或重复账本")
                    saved = expected[code]
                    maximum = max(maximum, ledger_check.match(row, saved))
                    if row["trial"] != "full":
                        guard(
                            saved["conservative"]
                            == (saved["doubled"] and row["upper_within"]),
                            "保守口径达标标记不同",
                        )
                    for field in totals:
                        totals[field] += row[field]
                    done.add(code)
            con.unregister("bars")
    guard(
        set(expected) == done and all(book["audit"][k] == v for k, v in totals.items()),
        "账户或明细数不全",
    )
    # match() has already required difference == 0 on each row.
    return {
        **totals,
        "accounts": len(done),
        "max_money_error_fen": book["audit"]["max_difference_fen"],
        "max_drawdown_error": maximum,
    }
