"""Rebuildable research records, isolated from earlier studies and from the display."""

from importlib.metadata import version

import numpy as np
import pandas as pd

from features import Market
from flow import OUT, PLAN
from flow.accounts import campaign
from flow.features import IDS, panel
from flow.learn import CREDIT, combine, train
from flow.quotes import RECEIPT, VALUES
from growth.design import load
from growth.inputs import market
from growth.model import read_scores
from growth.study import INDEX, completed
from ingest import ROOT, sha, write_json
from quality.snapshot import SAVED_RECORD
from reconcile import checked

REG = OUT / "plan.json"
FIT_FILES = (
    "flow/plan.json",
    "flow/pressure.py",
    "flow/learn.py",
    "flow/features.py",
    "flow/quotes.py",
    "features.py",
    "signals.py",
    "growth/model.py",
    "growth/inputs.py",
    "universe.py",
    "regime/state.py",
    "regime/plan.json",
    "rotation/factors.py",
    "rotation/plan.json",
    "data/all/manifest.json",
    "data/dev/features.json",
    "data/growth/manifest.json",
)
ACC_FILES = (
    "flow/accounts.py",
    "growth/trade.py",
    "growth/risk.py",
    "growth/audit.py",
    "growth/merger.json",
    "conversions.json",
    "ledger.py",
    "backtest.py",
    "reserved.py",
    "regime/portfolio.py",
    "reconcile.py",
    "growth/goals.py",
)
SAMPLES = ("dev", "recent")
SCENARIOS = ("standard", "double", "prefunded")


def rules():
    r = load(REG)
    plan = load(PLAN)
    checked(
        r["source"] == sha(PLAN)
        and r["growth"] == sha(INDEX)
        and r["financial"] == sha(SAVED_RECORD)
        and r["plan"] == plan,
        "六期规则或来源已经变更",
    )
    return plan


def fingerprints(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def score_inputs():
    rules()
    return {
        "files": fingerprints(
            [REG, INDEX, RECEIPT, VALUES, *[ROOT / p for p in FIT_FILES]]
        ),
        "versions": {k: version(k) for k in ["numpy", "pandas", "lightgbm", "pyarrow"]},
    }


def prepare():
    folder, ref, _ = completed()
    m = market()
    recent = Market("all")
    checked(
        m.days == recent.days[: len(m.days)]
        and m.last == "2024-12-31"
        and m.cfg == recent.cfg,
        "两个阶段边界不一致",
    )
    reference = read_scores(m, folder)
    z, x, y = combine(panel(m, folder=folder), panel(recent, recent=True))
    # No return window may cross into the newer series when the samples are joined.
    checked(
        y.loc[z["sample"].eq("dev") & y.gain.notna(), "rank_end"].max() < len(m.days),
        "跨越开发期限",
    )
    return (m, recent), ref, reference, z, x, y


def fit(root=OUT):
    inputs = score_inputs()
    markets, ref, reference, z, x, y = prepare()
    recent = markets[1]
    print("按周滚动训练", z.groupby("sample").size().to_dict(), flush=True)
    scored, records = train(
        z, x, y, recent.days, recent.cfg["model"], reference, output=root / "models"
    )
    checked(score_inputs() == inputs, "训练期间输入有变化")
    path = root / "scores.parquet"
    scored.to_parquet(path, index=False, compression="zstd")
    meta = {
        "inputs": inputs,
        "models": records,
        "sha256": sha(path),
        "weeks": scored.t.nunique(),
        "rows": len(scored),
    }
    write_json(root / "fits.json", meta)
    return scored, markets, ref


def check_scores(root=OUT):
    cfg = rules()
    info = load(root / "fits.json")
    path = root / "scores.parquet"
    checked(
        score_inputs() == info["inputs"] and sha(path) == info["sha256"],
        "历史模型或评分输入已变化",
    )
    z = pd.read_parquet(path)
    checked(
        len(z) == info["rows"]
        and z.t.nunique() == info["weeks"] == 509
        and not z.duplicated(["signal", "code"]).any()
        and z.loc[z["sample"] == "snapshot", "gain"].isna().all()
        and z.loc[z["sample"] == "snapshot", "execute"].eq("").all()
        and z.value_date.lt(z.signal).all()
        and z.fit.le(z.signal).all()
        and np.isfinite(z[list(cfg["blocks"])]).all().all(),
        "时间顺序或评分内容异常",
    )
    np.testing.assert_allclose(
        z[CREDIT + ["bias"]].sum(axis=1), z.combined, rtol=0, atol=1e-10
    )
    groups = z.groupby("fit", sort=False).signal.agg(["min", "max", "size"])
    expected = {(k, d) for k in cfg["blocks"] for d in groups.index}
    for log in info["models"]:
        k, d = log["arm"], log["from"]
        checked(
            (k, d) in expected
            and log["model"] == f"{k}-{d}.txt"
            and log["last_label"] <= d
            and tuple(groups.loc[d]) == (d, log["to"], log["predictions"])
            and sha(root / "models" / log["model"]) == log["sha256"],
            "模型归档或训练日期错误",
        )
        expected.remove((k, d))
    checked(not expected, "缺失滚动模型")
    return z


def book_inputs(root):
    return {
        "fit": sha(root / "fits.json"),
        "files": fingerprints([ROOT / p for p in ACC_FILES]),
    }


def read_entry(where, inputs):
    receipt = load(where / "receipt.json")
    checked(
        receipt["inputs"] == inputs
        and all(sha(where / p) == v for p, v in receipt["tables"].items()),
        "回测账本或参数变更",
    )
    return load(where / "summary.json")


def ledger(root, markets, ref, scored, *, reuse=True):
    cfg = rules()
    inputs = book_inputs(root)
    rows = {}
    for ix, sample in enumerate(SAMPLES):
        m = markets[ix]
        rows[sample] = {}
        z = scored[scored["sample"] == sample].reset_index(drop=True)
        for key in cfg["blocks"]:
            rows[sample][key] = {}
            for mode in SCENARIOS:
                where = root / "ledgers" / sample / key / mode
                if reuse and (where / "receipt.json").is_file():
                    result = read_entry(where, inputs)
                else:
                    result, book = campaign(
                        m,
                        z[IDS + [key]].copy(),
                        key,
                        mode,
                        recent=bool(ix),
                        ref=ref if key == "price" and ix == 0 else None,
                    )
                    where.mkdir(parents=True, exist_ok=True)
                    files = {}
                    for table, values in book.items():
                        path = where / f"{table}.parquet"
                        pd.DataFrame(values).to_parquet(
                            path, index=False, compression="zstd"
                        )
                        files[path.name] = sha(path)
                    path = where / "summary.json"
                    write_json(path, result)
                    files[path.name] = sha(path)
                    write_json(
                        where / "receipt.json", {"inputs": inputs, "tables": files}
                    )
                    result = read_entry(where, inputs)
                rows[sample][key][mode] = result
                main = result["full"]
                print(
                    sample,
                    key,
                    mode,
                    f"期末 {main['end_fen'] / 100:,.2f}  含开盘 {main['risk']['drawdown']:.2%}",
                    flush=True,
                )
    checked(book_inputs(root) == inputs, "模拟期间输入变化")
    write_json(root / "books.json", rows)
    lock = {
        "files": {
            str(p.relative_to(root)): sha(p)
            for p in [
                root / "fits.json",
                root / "books.json",
                *sorted((root / "ledgers").glob("*/*/*/receipt.json")),
            ]
        },
        "accounts": sum(
            v["audit"]["accounts"]
            for v0 in rows.values()
            for v1 in v0.values()
            for v in v1.values()
        ),
    }
    write_json(root / "completed.json", lock)
    return rows


def review(root=OUT):
    z = check_scores(root)
    cfg = rules()
    receipt = load(root / "completed.json")
    checked(
        len(receipt["files"]) == 2 + len(SCENARIOS) * len(SAMPLES) * len(cfg["groups"])
        and all(sha(root / p) == d for p, d in receipt["files"].items()),
        "结果文件变化",
    )
    rows = load(root / "books.json")
    inputs = book_inputs(root)
    count = 0
    for sample in SAMPLES:
        for key in cfg["groups"]:
            for mode in SCENARIOS:
                where = root / "ledgers" / sample / key / mode
                item = read_entry(where, inputs)
                a = item["audit"]
                checked(
                    item == rows[sample][key][mode]
                    and a["max_difference_fen"] == 0
                    and a["accounts"]
                    == len(item["trials"]) + 1
                    == (74 if sample == "dev" else 1),
                    "回测复核不符",
                )
                count += a["accounts"]
    checked(count == receipt["accounts"] == 1575, "模拟账户数量不符")
    return z, rows


def run(root=OUT):
    if (root / "completed.json").is_file():
        return review(root)
    if (root / "fits.json").is_file():
        scored = check_scores(root)
        _, ref, _ = completed()
        markets = market(), Market("all")
    else:
        scored, markets, ref = fit(root)
    ledger(root, markets, ref, scored)
    return review(root)
