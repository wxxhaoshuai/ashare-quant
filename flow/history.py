"""One isolated history, one fixed baseline and no tuning after viewing results."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from features import Market
from flow import HERE, OUT
from flow.accounts import campaign
from flow.archive import SCENARIOS, review
from flow.features import IDS
from flow.funding import REGISTER, funding_fit, observations
from flow.history_fetch import REG, spec
from flow.history_source import MANIFEST, read
from flow.history_stats import describe
from flow.overlay import MODELS, POOLS
from flow.overlay import run as portfolios
from flow.pnl import attribute
from growth.design import load
from ingest import ROOT, sha, write_json
from reconcile import checked

DEST = OUT / "exchange"
SOURCE_FILES = [
    HERE / k
    for k in (
        "history.py",
        "history_fetch.py",
        "history_source.py",
        "history_stats.py",
        "funding.py",
        "overlay.py",
        "pnl.py",
        "credit.py",
        "margin.py",
        "analysis.py",
    )
]
POOL_NAMES = {
    "full": "全部合格股",
    "complete": "融资可比池",
    "high": "仅融资偏高",
    "learned": "学习融资权重",
}
PREDICTOR_NAMES = {"price": "原价量", "combined": "综合模型"}
EXPERIMENTS = [(k, m) for k in MODELS for m in POOLS] + [("combined", "learned")]


def inputs():
    spec()
    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in [REG, REGISTER, MANIFEST, OUT / "completed.json", *SOURCE_FILES]
    }


def _day_frame(rows, before):
    x = pd.DataFrame(rows)
    checked("date" in x, "账页缺少日期")
    return (
        x[x.date < before]
        .drop(columns=["strategy"], errors="ignore")
        .reset_index(drop=True)
    )


def before_active(baseline, new, first):
    """The new layer has no effect until 52 mature input weeks are available."""
    checked(set(baseline) == set(new), "账户表数变化")
    for key in new:
        pd.testing.assert_frame_equal(
            _day_frame(baseline[key], first),
            _day_frame(new[key], first),
            check_exact=True,
        )


def _book(where, book, result):
    where.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for page, seq in book.items():
        path = where / f"{page}.parquet"
        pd.DataFrame(seq).to_parquet(path, index=False, compression="zstd")
        hashes[path.name] = sha(path)
    write_json(where / "summary.json", result)
    hashes["summary.json"] = sha(where / "summary.json")
    write_json(where / "receipt.json", {"tables": hashes})
    return attribute(where)


def _add(books, results, market, z, first):
    data = z[z["sample"] == "recent"][[*IDS, "funded"]].reset_index(drop=True)
    books["combined"]["learned"] = {}
    results["combined"]["learned"] = {}
    for scene in SCENARIOS:
        out, book = campaign(market, data, "funded", scene, recent=True)
        before_active(books["combined"]["full"][scene], book, first)
        books["combined"]["learned"][scene] = book
        results["combined"]["learned"][scene] = out


def _summarize(root, results, books, first):
    summaries = []
    navs = []
    for k, pool in EXPERIMENTS:
        for scene in SCENARIOS:
            book = books[k][pool][scene]
            item = results[k][pool][scene]
            r = item["full"]
            proof = item["audit"]
            checked(
                proof["accounts"] == 1
                and proof["max_difference_fen"] == 0
                and proof["days"] == 471
                and not item["trials"],
                "融资执行账有差异",
            )
            where = root / "ledgers" / k / pool / scene
            pnl = _book(where, book, item)
            orders = pd.DataFrame(book["orders"])
            blocked = orders.loc[orders.filled == 0, "reason"].value_counts().to_dict()
            nav = pd.DataFrame(book["nav"])
            checked(
                len(nav) == 471
                and nav.date.is_unique
                and nav.date.is_monotonic_increasing
                and first in set(nav.date)
                and sum(blocked.values()) == r["orders"] - r["fills"],
                "成交记录不全",
            )
            row = {
                key: r[key]
                for key in [
                    "start_fen",
                    "end_fen",
                    "total",
                    "cost_fen",
                    "turnover",
                    "average_weight",
                    "orders",
                    "fills",
                    "first",
                    "last",
                ]
            }
            anchor = int(nav[nav.date < first].equity.iloc[-1])
            middle = int(nav[nav.date < "2026-01-01"].equity.iloc[-1])
            row.update(
                {
                    "model": k,
                    "pool": pool,
                    "mode": scene,
                    "name": PREDICTOR_NAMES[k] + " · " + POOL_NAMES[pool],
                    "open_dd": r["risk"]["drawdown"],
                    "upper": r["risk"]["upper"],
                    "active_from": first,
                    "active_start_fen": anchor,
                    "active_total": r["end_fen"] / anchor - 1,
                    "period_2025": middle / r["start_fen"] - 1,
                    "period_2026": r["end_fen"] / middle - 1,
                    "rejected": sum(blocked.values()),
                    "reasons": blocked,
                    "price_fen": pnl["price_fen"],
                    "dividend_fen": pnl["dividend_fen"],
                    "net_fen": pnl["net_fen"],
                    "top": pnl["top"],
                    "bottom": pnl["bottom"],
                    "yearly": pnl["by_year"],
                    "error_fen": pnl["max_difference_fen"],
                }
            )
            summaries.append(row)
            navs.append(nav.assign(model=k, pool=pool, mode=scene))
    checked(len(summaries) == 21, "未完整覆盖交易条件")
    for s in summaries:
        matched = next(
            a
            for a in summaries
            if a["model"] == s["model"]
            and a["mode"] == s["mode"]
            and a["pool"] == "complete"
        )
        s["vs_complete"] = s["total"] - matched["total"]
        other = next(
            a
            for a in summaries
            if a["model"] == s["model"]
            and a["mode"] == s["mode"]
            and a["pool"] == "full"
        )
        s["vs_full"] = s["total"] - other["total"]
        if s["pool"] == "learned":
            checked(
                other["active_start_fen"] == s["active_start_fen"],
                "融资校正激活前资金不同",
            )
    return summaries, pd.concat(navs, ignore_index=True)


def seal(root=DEST):
    """Build one fixed set of predictions and accounts, and bind them to normalized source records."""
    if (root / "complete.json").exists():
        return review_history(root)
    previous = inputs()
    raw, meta = read()
    scores, _ = review()
    m = Market("all")
    scores = scores.loc[scores["sample"].isin(["recent", "snapshot"])].reset_index(
        drop=True
    )
    obs = observations(m.panel, scores, raw, meta)
    pd.testing.assert_frame_equal(obs[IDS], scores[IDS], check_exact=True)
    checked(
        len(obs) == 29996 and obs.t.nunique() == 101 and ("gain" not in obs),
        "近期股票与观察时钟不符",
    )
    root.mkdir(exist_ok=True, parents=True)
    obs.to_parquet(root / "observations.parquet", index=False, compression="zstd")
    # Only now expose past outcome fields to the funding estimator.
    adjustment, logs = funding_fit(obs, scores.gain)
    write_json(root / "coefficients.json", {"fits": logs})
    extended = pd.concat([obs, adjustment], axis=1)
    extended.to_parquet(root / "predictions.parquet", index=False, compression="zstd")
    stats, weekly = describe(extended, scores.gain)
    checked(
        stats["coverage"]["weeks"] == 100 and stats["coverage"]["valid_weeks"] == 96,
        "融资观察周数异常",
    )
    weekly.to_parquet(root / "weekly.parquet", index=False, compression="zstd")
    write_json(root / "effects.json", stats)
    results, books = portfolios(m, obs)
    start = stats["coverage"]["active_execute"]
    _add(books, results, m, extended, start)
    table, nav = _summarize(root, results, books, start)
    write_json(root / "accounts.json", {"rows": table})
    nav.to_parquet(root / "nav.parquet", index=False, compression="zstd")
    checked(previous == inputs(), "历史融资分析期间输入发生变化")
    files = {
        str(p.relative_to(root)): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "complete.json"
    }
    write_json(
        root / "complete.json",
        {
            "inputs": previous,
            "files": files,
            "source": meta["summary"],
            "model_fits": sum(x["active"] for x in logs),
            "accounts": len(table),
            "added_accounts": len(table) - 6,
            "account_days": len(nav),
            "orders": sum(r["orders"] for r in table),
            "max_error_fen": max(r["error_fen"] for r in table),
        },
    )
    return review_history(root)


def review_history(root=DEST):
    note = load(root / "complete.json")
    checked(
        note["inputs"] == inputs()
        and note["accounts"] == 21
        and note["added_accounts"] == 15
        and note["max_error_fen"] == 0
        and note["account_days"] == 21 * 471
        and all(sha(root / name) == value for name, value in note["files"].items()),
        "历史融资结果或原始输入变化",
    )
    rows = load(root / "accounts.json")["rows"]
    weekly = pd.read_parquet(root / "weekly.parquet")
    predictions = pd.read_parquet(root / "predictions.parquet")
    raw = pd.read_parquet(root / "observations.parquet")
    nav = pd.read_parquet(root / "nav.parquet")
    details = load(root / "effects.json")
    coeff = load(root / "coefficients.json")["fits"]
    pd.testing.assert_frame_equal(raw, predictions[raw.columns], check_exact=True)
    checked(
        raw.shape[0] == 29996
        and not raw.duplicated(["signal", "code"]).any()
        and len(weekly) == 100
        and weekly.signal.is_monotonic_increasing
        and len(coeff) == 26
        and "gain" not in predictions
        and predictions.credit_last.lt(predictions.signal).all()
        and predictions.fit_day.le(predictions.signal).all()
        and {(r["model"], r["pool"], r["mode"]) for r in rows}
        == {(m, p, k) for m, p in EXPERIMENTS for k in SCENARIOS}
        and len(rows) == 21
        and len(nav) == note["account_days"],
        "融资记录时钟或可复核性异常",
    )
    for r in rows:
        path = root / "ledgers" / r["model"] / r["pool"] / r["mode"]
        checked(
            sha(path / "summary.json")
            == load(path / "receipt.json")["tables"]["summary.json"]
            and r["end_fen"] == load(path / "summary.json")["full"]["end_fen"]
            and r["net_fen"] == r["end_fen"] - r["start_fen"],
            "融资账户摘要不一致",
        )
    return {
        "note": note,
        "accounts": rows,
        "weekly": weekly,
        "predictions": predictions,
        "nav": nav,
        "effects": details,
        "coefficients": coeff,
    }


def reproduce():
    """Rerun model corrections, trades, diagnostic bins and P&L, in an isolated directory."""
    from flow.history_source import build

    build(verify=True)
    original = review_history()
    with TemporaryDirectory(prefix="funding-replication-") as temp:
        fresh = seal(Path(temp))
        checked(
            original["note"] == fresh["note"],
            "交易所历史融资分组、模型和账户无法逐字节复现",
        )
    result = {
        "parent": sha(DEST / "complete.json"),
        "bytestable": True,
        "accounts": len(original["accounts"]),
        "forecasts": len(original["predictions"]),
    }
    write_json(OUT / "exchange_reproduction.json", result)
    return result
