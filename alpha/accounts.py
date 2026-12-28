"""Independent phase-eight restarts of the frozen phase-six peaks_price account.

Only weekly scores vary. No training labels, model fitting, quote requests, or
access to the forward simulation. Amounts are integer fen throughout the ledger.
"""

import hashlib
import json
import re
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pandas.api.types import is_float_dtype, is_integer_dtype

from alpha import OLD, PLAN, ROOT
from alpha.common import encode, guard, read, sha, write
from features import Market
from flow import archive, pnl
from flow.accounts import BASE, FIELDS, _calendar, _check_conversions, _prepare
from growth import peaks, risk
from growth.audit import validate_book
from growth.design import design
from growth.goals import Trial, benchmark_row
from growth.inputs import market
from growth.trade import TABLES, simulate

FIRST = "2022-01-01"
META = [*FIELDS, "sample"]
CAPITAL = 100_000_000


def _panel(rows, arms, reference):
    guard(rows.columns.is_unique and "price" in arms, "评分列重复或缺少原价量")
    for k, name in arms.items():
        guard(
            isinstance(k, str)
            and re.fullmatch("[a-z][a-z0-9_]{0,63}", k)
            and not re.search(
                r"gain|label|future|outcome|target|return|fwd|forward|^y$|^ret", k
            )
            and k not in [*META, "buffered"]
            and isinstance(name, str)
            and name.strip(),
            f"无效评分或含未来标签 {k}",
        )
    fields = [*META, *arms]
    guard(set(fields) <= set(rows), "缺少评分或标识列")
    # Keep the last December signal executing in January. Exclude the final
    # unexecuted snapshot. The full pool and its tie-breaking order are locked.
    z = rows.loc[rows.execute >= FIRST, fields].reset_index(drop=True)
    keys = [*META, "price"]
    expected = reference.loc[reference.execute >= FIRST, keys].reset_index(drop=True)
    guard(
        len(z) == len(expected)
        and all(np.array_equal(z[k].to_numpy(), expected[k].to_numpy()) for k in keys),
        "六期原价量、行业、交易时钟、名单或顺序发生变化",
    )
    for k in arms:
        guard(
            (is_float_dtype(z[k]) or is_integer_dtype(z[k]))
            and np.isfinite(z[k].to_numpy(dtype=float)).all(),
            f"评分 {k} 缺失或无效",
        )
    return z


def _dates(m, plan, recent):
    full, windows, times = _calendar(m, plan, recent)
    if recent:
        # The last December stops on the 11th. Counting distinct months alone
        # would incorrectly qualify the recent segment as a two-year account.
        guard(not windows and full.last == "2026-12-11", "近期不足两年")
        return full, windows, times
    windows = [w for w in windows if w.first >= FIRST]
    guard(
        len(windows) == 13
        and windows[0].anchor == "2021-12-31"
        and windows[-1].last == full.last == "2024-12-31",
        "两年窗口缺失或日期不符",
    )
    full = Trial("full", windows[0].anchor, windows[0].first, full.last, False)
    return full, windows, [t for t in times if m.days[t + 1] >= FIRST]


@contextmanager
def _ledgers(folder, verify):
    """Use growth.trade.read_account layout. Compare every row group on replay."""
    if folder is None:
        yield lambda *_: None
        return
    if not verify:
        folder.mkdir(parents=True, exist_ok=False)
    checks, tables = {}, {}
    counts = Counter()
    with ExitStack() as stack:

        def record(key, book, proof):
            groups = {}
            for name in TABLES:
                rows = book[name]
                if not rows:
                    continue
                data = pa.Table.from_pylist(rows)
                data = data.append_column("trial", pa.array([key] * len(rows)))
                if name not in tables:
                    path = folder / f"{name}.parquet"
                    stream = (
                        pq.ParquetFile(path)
                        if verify
                        else pq.ParquetWriter(path, data.schema, compression="zstd")
                    )
                    tables[name] = stack.enter_context(stream)
                groups[name] = counts[name]
                counts[name] += 1
                if verify:
                    saved = tables[name].read_row_group(groups[name])
                    guard(saved.equals(data), f"重放明细不符 {key}/{name}")
                else:
                    tables[name].write_table(data, row_group_size=len(rows))
            checks[key] = dict(groups=groups, **proof)

        yield record
        if verify:
            guard(
                all(t.num_row_groups == counts[n] for n, t in tables.items()),
                "明细组数不符",
            )
    hashes = {n: sha(folder / f"{n}.parquet") for n in tables}
    receipt = {"files": hashes, "accounts": checks}
    if verify:
        guard(receipt == read(folder / "audit.json"), "明细审计不符")
    else:
        write(folder / "audit.json", receipt, sealed=True)


def _run(m, prepared, plan, arm, scenario, trial):
    rolling = trial.key != "full"
    book = simulate(m, prepared, plan, arm, scenario, trial, goal_exit=rolling)
    target = CAPITAL * plan["goal"]["multiple"]
    exit_on = next(
        (
            w["date"]
            for w in book["schedule"]
            if rolling and w["prior_equity"] >= target
        ),
        None,
    )
    proof, info = validate_book(m, plan, trial, arm, book, scenario, exit_on=exit_on)
    _check_conversions(m, trial, book, prepared[2])
    marks = risk.one_book(m, plan, info, book)
    end = book["nav"][-1]
    guard(
        info["start_fen"] == CAPITAL
        and proof["max_difference_fen"] == 0
        and proof["final_equity_fen"] == info["end_fen"],
        "账户未从现金重启或对账存在差异",
    )
    row = dict(
        **info,
        risk=marks,
        exit_day=exit_on,
        qualified=bool(info.get("doubled") and marks["within"]),
        conservative=bool(info.get("doubled") and marks["upper_within"]),
        cash_goal=bool(
            exit_on and end["cash"] >= target and not end["market"] and marks["within"]
        ),
    )
    return row, book, proof


def _attribute(row, book, mode):
    result, costs, gross, reserve = pnl._rebuild(
        *(pd.DataFrame(book[k]) for k in pnl.TABLES),
        start=CAPITAL,
        multiple=2 if mode == "double" else 1,
    )
    guard(
        all(row[k] == result[k] for k in ("days", "end_fen", "cost_fen"))
        and all(costs[k] == row["costs"][k] for k in pnl.FEES)
        and (gross, reserve) == (row["gross_dividends"], row["dividend_reserve"]),
        "逐笔盈亏、分红或费用复算不符",
    )
    return result


def _windows(rows):
    def disjoint(items):
        last, n = "", 0
        for w in sorted(items, key=lambda w: w["last"]):
            if w["first"] > last:
                n += 1
                last = w["last"]
        return n

    hits = [w for w in rows if w["qualified"]]
    return {
        "n": len(rows),
        "hits": len(hits),
        "disjoint": disjoint(hits),
        "disjoint_n": disjoint(rows),
        "conservative_hits": sum(w["conservative"] for w in rows),
        "cash_hits": sum(w["cash_goal"] for w in rows),
    }


def _segment(m, plan, z, arms, sample, dest, verify, result):
    recent = sample == "recent"
    full, trials, times = _dates(m, plan, recent)
    guard(m.cfg["capital_cny"] == plan["capital_cny"] == 1_000_000, "起始资金异常")
    quotes = m.index.loc[full.anchor : full.last, "H00300"]
    curves = result["nav"][sample] = {
        "dates": quotes.index.tolist(),
        "bench": np.rint(CAPITAL * quotes.to_numpy() / quotes.iloc[0])
        .astype(np.int64)
        .tolist(),
        "arms": {},
    }
    audit = result["audit"]
    base = next(a for a in peaks.arms(plan) if a["id"] == BASE)
    benchmarks = {t.key: benchmark_row(m, t, plan)["total"] for t in [full, *trials]}
    control = {}
    for k in ["price", *sorted(set(arms) - {"price"})]:
        arm = {**base, "id": f"peaks_{k}", "signal": k}
        prepared = _prepare(m, z[[*FIELDS, k]], k, plan, arm, times, recent)
        paths = curves["arms"][k] = {}
        for mode in archive.SCENARIOS:
            folder = dest / sample / k / mode if dest else None
            if k == "price":
                source = OLD / "ledgers" / ("recent" if recent else "dev") / k / mode
                saved = archive.read_entry(source, archive.book_inputs(OLD))
                refs = (
                    {"full": saved["full"]}
                    if recent
                    else {r["key"]: r for r in saved["trials"] if r["first"] >= FIRST}
                )
                guard(
                    set(refs) == ({"full"} if recent else {t.key for t in trials}),
                    "六期可比窗口缺失",
                )
            windows = []
            with _ledgers(folder, verify) as record:
                for trial in [full, *trials]:
                    row, book, proof = _run(m, prepared, plan, arm, mode, trial)
                    record(trial.key, book, proof)
                    audit.update(
                        {f: proof[f] for f in ("days", "orders", "payments", "marks")}
                    )
                    audit["accounts"] += 1
                    if k == "price":
                        control[mode, trial.key] = row["total"]
                        if trial.key in refs:
                            guard(
                                row == refs[trial.key],
                                f"六期原价量复算不符 {mode}/{trial.key}",
                            )
                            audit["matched_controls"] += 1
                        if recent:
                            for table in TABLES:
                                saved_table = pq.read_table(source / f"{table}.parquet")
                                guard(
                                    saved_table.equals(
                                        pa.Table.from_pylist(book[table])
                                    ),
                                    f"六期近期明细不同 {table}",
                                )
                    marks = row["risk"]
                    bench = benchmarks[trial.key]
                    row.update(
                        sample=sample,
                        arm=k,
                        name=arms[k],
                        scenario=mode,
                        net_fen=row["end_fen"] - CAPITAL,
                        open_dd=marks["drawdown"],
                        open_within=marks["within"],
                        upper=marks["upper"],
                        upper_within=marks["upper_within"],
                        bench=bench,
                        vs_price=row["total"] - control[mode, trial.key],
                        vs_bench=row["total"] - bench,
                    )
                    if trial.key == "full":
                        primary = row
                        primary["pnl"] = _attribute(row, book, mode)
                        paths[mode] = [CAPITAL, *(r["equity"] for r in book["nav"])]
                    else:
                        windows.append(row)
            primary.update(_windows(windows))
            result["accounts"].append(primary)
            result["windows"].extend(windows)


def _files(folder):
    return {
        str(p.relative_to(folder)): sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p != folder / "receipt.json"
    }


def _plan():
    plan = design()
    protocol = read(PLAN)
    guard(
        protocol["research_only"]
        and not protocol["trade"]
        and protocol["clock_by"] == "execute"
        and protocol["epochs"]["validation"] == [FIRST, "2024-12-31"]
        and protocol["epochs"]["recent"] == ["2025-01-01", "2026-12-11"]
        and protocol["goal"] == plan["goal"],
        "研究范围或账户门槛变更",
    )
    frozen = OLD / "completed.json"
    guard(
        sha(frozen) == protocol["upstream"]["artifacts/flow/completed.json"],
        "六期归档变更",
    )
    files = read(frozen)["files"]
    receipts = [
        f"ledgers/{tag}/price/{mode}/receipt.json"
        for mode in archive.SCENARIOS
        for tag in ("dev", "recent")
    ]
    guard(
        all(sha(OLD / f) == files[f] for f in ["fits.json", *receipts]),
        "六期基线记录不符",
    )
    return plan


def _evaluate(rows, arms, dest, replay):
    plan = _plan()
    z = _panel(rows, arms, archive.check_scores())
    inputs = {
        "arms": arms,
        "rows": len(z),
        "weeks": z.t.nunique(),
        "scores": sha(OLD / "scores.parquet"),
        "flow": archive.book_inputs(OLD),
        "engine": sha(__file__),
        "protocol": sha(PLAN),
        "attribution": sha(ROOT / "flow/pnl.py"),
        "signals": {
            k: hashlib.sha256(z[k].to_numpy(dtype="<f8").tobytes()).hexdigest()
            for k in arms
        },
        "goal": plan["goal"],
        "windows": "验证区按月从现金重启，两年窗口相互重叠，近期未满两年。翻倍按期末权益和开收盘回撤判定，连续账户不止盈。",
        "benchmark": "H00300 全收益指数满仓，收益差为同段累计收益率之差。",
    }
    result = {
        "inputs": inputs,
        "accounts": [],
        "windows": [],
        "nav": {},
        "audit": Counter(max_difference_fen=0),
    }
    if replay:
        guard(read(dest / "summary.json")["inputs"] == inputs, "账户输入变化")
    for sample, tag, loader in (
        ("validation", "dev", market),
        ("recent", "recent", lambda: Market("all")),
    ):
        data = z.loc[z["sample"] == tag].reset_index(drop=True)
        _segment(loader(), plan, data, arms, sample, dest, replay, result)
    guard(result["audit"]["matched_controls"] == 42, "原价量对照不完整")
    result = json.loads(encode(result))
    guard(
        sha(__file__) == inputs["engine"] and sha(PLAN) == inputs["protocol"],
        "评估期间规则变化",
    )
    if replay:
        guard(read(dest / "summary.json") == result, "账户摘要重放不符")
    elif dest:
        write(dest / "summary.json", result, sealed=True)
        write(dest / "receipt.json", {"files": _files(dest)}, sealed=True)
    return result


def evaluate(rows, arms, *, output=None):
    """Replay from an immutable baseline into memory or a new ledger directory."""
    folder = Path(output) if output is not None else None
    if folder is None:
        return _evaluate(rows, arms, None, False)
    if folder.exists() and any(folder.iterdir()):
        return verify(rows, arms, output=folder)
    # A failed run must not leave a directory that looks like a sealed account.
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".alpha-books-") as stage:
        books = Path(stage) / "books"
        result = _evaluate(rows, arms, books, False)
        books.rename(folder)
    return result


def verify(rows, arms, *, output):
    """Read-only deterministic rerun, including all orders, decisions and daily marks."""
    folder = Path(output)
    guard((folder / "receipt.json").is_file(), "账户明细未封存")
    guard(
        read(folder / "receipt.json") == {"files": _files(folder)},
        "账户文件增删或指纹变化",
    )
    return _evaluate(rows, arms, folder, True)
