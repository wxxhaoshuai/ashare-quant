"""Preregistered supplemental check of each new factor's marginal trading effect.

All original five mixtures and their gates stay intact. This diagnostic asks what
adding just one term to the fixed baseline would have done, for all 41 terms.
"""

from datetime import date
from math import ceil

import numpy as np
import pandas as pd

from alpha import (
    OUT,
    PLAN,
    accounts,
    blend,
    design,
    endpoint,
    storage,
    training,
    validation,
)
from alpha.common import guard, read, sha, write
from alpha.panel import FUTURE, META, PROTOCOL

PROOF = OUT / "increment_plan.json"
MODES = ("standard", "double")


def keys(catalog):
    return {
        k: f"extra{i:02}"
        for i, k in enumerate(
            sorted(k for k, v in catalog.items() if v["family"] != "base"), 1
        )
    }


def registration(create=False):
    design.lock()
    endpoint.rationale()
    cfg = read(PLAN)
    receipt = read(training.RECORD)
    guard(receipt["file"] == sha(training.SEARCH), "训练记录有变化")
    cat = design.catalog(read(training.SEARCH))
    document = {
        "scope": "单项增量补充检验，主方案和原有组合完全不变。仅作历史解释。事前登记、训练后确定，验证结果不用于选择版本或方向。",
        "protocol": sha(PROTOCOL),
        "revision": sha(endpoint.REVISION),
        "selection": sha(training.RECORD),
        "arms": keys(cat),
        "blend": "逐一检查全部 41 个新增指标，每次仅将原量价排名的 20% 替换为同周同向的单项排名。该项覆盖低于80%时整周退回原排名，单只缺失也退回原排名。两段均要求至少80%的周真实使用。",
        "ledger": "六期相同账本、周调仓、100万元现金起点。三种成本假设与13个重启窗口。要求标准和双倍成本在每段都盈利、胜过原价量、开收盘回撤及保守上界均不超过25%。",
        "test": "逐自然周取最后净值，比较与同期原价量的周对数收益差。标准和双倍情形共同校正，每一段对两种情形乘41个指标至多82列做循环分块。重抽已经形成的收益差，不在重抽中重新撮合。每段各长度下界均须为正。仅作敏感性，判断是否有证据还须同时满足主因子门槛、覆盖及账本要求。",
        "method": cfg["evaluation"],
        "seeds": [cfg["evaluation"]["seed"] + 10000 + i * 1000 for i in range(2)],
        "goal": "如实披露每段净盈亏和落后原因，不能据此改动模拟盘。",
    }
    if create and not PROOF.exists():
        guard(not (OUT / "r1/complete.json").exists(), "验证已经结束，不能补登记")
        write(PROOF, dict(document, locked=storage.clock()), sealed=True)
    prior = read(PROOF)
    guard(prior == dict(document, locked=prior["locked"]), "单项增量记录不一致")
    return prior


def portfolios(x, catalog, cfg):
    guard(
        not set(x) & FUTURE,
        "单项混合拒绝结果字段",
    )
    ids = keys(catalog)
    selected = x.loc[x.epoch.isin(blend.SAMPLES)].reset_index(drop=True)
    df = selected[META].copy()
    n = len(df)
    f = selected[list(ids)].to_numpy(float) * [catalog[k]["direction"] for k in ids]
    score = np.full_like(f, np.nan)
    stats = []
    for sig, ix in selected.groupby("signal", sort=False).indices.items():
        eligible = np.isfinite(f[ix])
        active = eligible.sum(0) >= ceil(cfg["minimum_coverage"] * len(ix))
        good = eligible & active[None, :]
        score[ix] = blend.individual(df.price.to_numpy()[ix], f[ix], good, cfg["extra"])
        for i, (k, v) in enumerate(ids.items()):
            stats.append(
                {
                    "epoch": selected.epoch.iat[ix[0]],
                    "signal": sig,
                    "factor": k,
                    "arm": v,
                    "active": bool(active[i]),
                    "used": int(good[:, i].sum()),
                    "rows": len(ix),
                }
            )
    guard(len(score) == n and np.isfinite(score).all(), "单项组合有缺失")
    arms = {
        "price": blend.ARMS["price"],
        **{v: catalog[k]["name"] for k, v in ids.items()},
    }
    return (
        pd.concat([df, pd.DataFrame(score, columns=list(ids.values()))], axis=1),
        arms,
        pd.DataFrame(stats),
    )


def weekly_logs(nav, ids):
    dates = nav["dates"]
    guard(len(dates) > 1 and dates == sorted(set(dates)), "对比净值日期缺失或乱序")
    weekly = {}
    for i, day in enumerate(dates[1:], 1):
        weekly[date.fromisoformat(day).isocalendar()[:2]] = i
    marks = [0, *weekly.values()]

    def moves(k, mode):
        curve = np.asarray(nav["arms"][k][mode], float)
        guard(
            len(curve) == len(dates)
            and curve[0] == 100_000_000
            and np.isfinite(curve).all()
            and (curve > 0).all(),
            "单项净值缺失或初始资金错误",
        )
        return np.diff(np.log(curve[marks] / curve[0]))

    columns = {}
    for mode in MODES:
        target = moves("price", mode)
        for key, arm in ids.items():
            columns[(key, mode)] = moves(arm, mode) - target
    return [dates[i] for i in marks[1:]], columns


def difference(row, reference):
    """Attribution against the same window and costs, measured in integer fen."""
    guard(
        (row["sample"], row["scenario"]) == (reference["sample"], reference["scenario"])
        and reference["arm"] == "price",
        "归因基线时期或费用不符",
    )
    for acct in (row, reference):
        guard(
            acct["pnl"]["price_fen"] + acct["pnl"]["dividend_fen"] - acct["cost_fen"]
            == acct["net_fen"],
            "价格、净分红、费用不能复原净损益",
        )
    return {
        "price_fen": row["pnl"]["price_fen"] - reference["pnl"]["price_fen"],
        "dividend_fen": row["pnl"]["dividend_fen"] - reference["pnl"]["dividend_fen"],
        "cost_fen": row["cost_fen"] - reference["cost_fen"],
        "net_fen": row["net_fen"] - reference["net_fen"],
    }


def summarize(ledger, stats, info, primary, threshold):
    cfg, ids = info["method"], info["arms"]
    records = ledger["accounts"]
    lookup = {(r["arm"], r["sample"], r["scenario"]): r for r in records}
    guard(len(lookup) == len(records) == (len(ids) + 1) * 6, "单项账户场景不足")
    checks = {
        k: {"evidence": bool(primary["checks"][k]["pass"]), "periods": {}} for k in ids
    }
    calibration = {}
    paths = []
    for s, sample in enumerate(blend.SAMPLES):
        dates, moves = weekly_logs(ledger["nav"][sample], ids)
        uncertainty = {}
        calibration[sample] = []
        mat = np.column_stack(list(moves.values()))
        for block in cfg["block_weeks"]:
            result = validation.bootstrap(mat, block, cfg, info["seeds"][s] + block)
            uncertainty[block] = result[:3]
            calibration[sample].append(result[-1])
        lookup_index = {k: i for i, k in enumerate(moves)}
        for key, arm in ids.items():
            w = stats[(stats.factor == key) & (stats.epoch == sample)]
            guard(len(w) > 0 and w.signal.is_unique, "单项覆盖周不完整")
            live = int(w.active.sum())
            coverage = live >= ceil(len(w) * threshold)
            section = {
                "active": live,
                "weeks": len(w),
                "used": int(w.used.sum()),
                "rows": int(w.rows.sum()),
                "coverage": coverage,
                "scenarios": {},
            }
            checks[key]["periods"][sample] = section
            for mode in MODES:
                r = lookup[arm, sample, mode]
                base = lookup["price", sample, mode]
                j = lookup_index[key, mode]
                vals = moves[key, mode]
                ends = np.log(r["end_fen"] / base["end_fen"])
                guard(
                    abs(vals.sum() - ends) < 1e-11
                    and abs(r["total"] - base["total"] - r["vs_price"]) < 1e-12,
                    "周收益无法复原期末差",
                )
                ok = bool(
                    r["net_fen"] > 0
                    and r["vs_price"] > 0
                    and r["open_within"]
                    and r["upper_within"]
                )
                bounds = {
                    str(b): [float(q[j]) if np.isfinite(q[j]) else None for q in a]
                    for b, a in uncertainty.items()
                }
                reliable = all(v[0] is not None and v[0] > 0 for v in bounds.values())
                section["scenarios"][mode] = {
                    "ledger_ok": ok,
                    "lower_ok": reliable,
                    "intervals": bounds,
                    "mean": float(vals.mean()),
                    "weeks": len(vals),
                }
                paths.append(
                    pd.DataFrame(
                        {
                            "date": dates,
                            "epoch": sample,
                            "factor": key,
                            "scenario": mode,
                            "log_increment": vals,
                        }
                    )
                )
    for v in checks.values():
        periods = v["periods"].values()
        v["used"] = all(m["coverage"] for m in periods)
        v["net_gate"] = all(
            t["ledger_ok"] for m in periods for t in m["scenarios"].values()
        )
        v["lower_gate"] = all(
            t["lower_ok"] for m in periods for t in m["scenarios"].values()
        )
        v["joint"] = v["evidence"] and v["used"] and v["net_gate"] and v["lower_gate"]
    keep = (
        "sample",
        "arm",
        "scenario",
        "net_fen",
        "end_fen",
        "cost_fen",
        "total",
        "cagr",
        "bench",
        "vs_bench",
        "vs_price",
        "open_dd",
        "open_within",
        "upper",
        "upper_within",
        "hits",
        "n",
        "fills",
        "orders",
    )
    out = {
        "checks": checks,
        "passed": [k for k, s in checks.items() if s["joint"]],
        "accounts": [
            {
                **{k: r[k] for k in keep},
                "difference": difference(
                    r, lookup["price", r["sample"], r["scenario"]]
                ),
            }
            for r in records
        ],
        "audit": ledger["audit"],
        "arms": ids,
        "calibration": calibration,
        "locked": info["locked"],
    }
    return out, pd.concat(paths, ignore_index=True)


def calculate(folder, frame, cat, primary, base, verify):
    info = registration()
    cfg = read(PLAN)
    prices, arms, stats = portfolios(frame, cat, cfg["mix"])
    guard(len(arms) == 42 and info["arms"] == keys(cat), "单项归档漏项")
    storage.table(folder / "increment_scores.parquet", prices, verify)
    storage.table(folder / "increment_coverage.parquet", stats, verify)
    apply = accounts.verify if verify else accounts.evaluate
    book = apply(prices, arms, output=folder / "increment_ledgers")
    guard(
        book["audit"]["accounts"] == 1890 and book["audit"]["max_difference_fen"] == 0,
        "单项账户不完整或对账失败",
    )
    guard(
        [r for r in book["accounts"] if r["arm"] == "price"]
        == [r for r in base["accounts"] if r["arm"] == "price"],
        "两组原价量结果不同",
    )
    result, paths = summarize(
        book, stats, info, primary, cfg["mix"]["minimum_coverage"]
    )
    storage.table(folder / "increment_weekly.parquet", paths, verify)
    return result
