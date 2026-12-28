"""Two controls, three fixed seeds, and the complete prior multiple-testing families."""

from math import ceil

import numpy as np
import pandas as pd

from alpha import contribution, diagnostics, validation
from alpha.common import guard, read
from p0 import ARCHIVE, R1, evidence, stability
from p0lab import BASE, DATES, MODES, SLOW, panel

CRITICAL = MODES[:2]


def comparisons():
    current = list(panel.registry())
    lag = ["s_" + k for k in current]
    return [
        *((k, BASE) for k in [SLOW, *current, *lag]),
        *((k, SLOW) for k in lag),
        *(("s_" + k, k) for k in current),
    ]


def required(k):
    return [BASE, SLOW] if k.startswith("s_") else [BASE]


def rank_test(data, cfg):
    meta = panel.catalog()
    labels = pd.read_parquet(R1 / "labels.parquet")
    target = labels[labels.epoch.isin(DATES)].reset_index(drop=True)
    frame = data[data.epoch.isin(DATES)].reset_index(drop=True)
    pieces = []
    referee = {}
    for basis in (BASE, SLOW):
        # Same controls except for the price score that the factor would actually join.
        chosen = {k: v for k, v in meta.items() if required(k)[-1] == basis}
        used = frame if basis == BASE else frame.assign(price=frame[SLOW])
        pieces.append(validation.weekly(used, target, chosen, cfg["method"]))
        referee[basis] = diagnostics.neutralization(
            used, target, chosen, pieces[-1], cfg["method"]
        )
    current = pd.concat(pieces, ignore_index=True)
    prior1 = pd.read_parquet(R1 / "weekly.parquet")
    prior2 = pd.read_parquet(ARCHIVE / "weekly.parquet")
    tables = [prior1[prior1.epoch.isin(DATES)], prior2, current]
    fixed = ["epoch", "horizon", "signal", "execute", "end", "size", "endpoints"]
    times = [
        t[fixed].drop_duplicates().sort_values(fixed, ignore_index=True) for t in tables
    ]
    for control in times[:2]:
        pd.testing.assert_frame_equal(control, times[-1], check_dtype=False)
    all_weeks = pd.concat(tables, ignore_index=True)
    factors = all_weeks.factor.unique().tolist()
    guard(
        len(factors) == 88
        and factors[-12:] == list(meta)
        and len(all_weeks) == len(times[0]) * 88
        and not all_weeks.duplicated(["signal", "horizon", "factor"]).any(),
        "排序假设跨轮遗漏、重复或时钟不一致",
    )
    registry = dict.fromkeys(factors)
    tests = []
    for seed in cfg["rank_seeds"]:
        result = validation.summarize(
            all_weeks, registry, {**cfg["method"], "seed": seed}
        )
        tests.append(
            {
                "seed": seed,
                "calibration": result["calibration"],
                "totals": result["totals"],
                "checks": {k: result["checks"][k] for k in meta},
            }
        )
    gates = {k: all(x["checks"][k]["pass"] for x in tests) for k in meta}
    proof = {
        "all": factors,
        "tested": len(factors),
        "spot_check": referee,
        "passed": gates,
        "nonoverlap": diagnostics.nonoverlap(current),
        "seeds": tests,
    }
    return proof, current


def _weekly(book):
    # Reconstruct both older releases instead of using a hand-picked prior set.
    previous = read(ARCHIVE / "books/summary.json")
    roles = read(ARCHIVE / "summary.json")["arms"]
    for epoch, times, prior in evidence.calendar_comparisons(previous, roles):
        nav = book["nav"][epoch]
        old = previous["nav"][epoch]
        guard(
            nav["dates"] == old["dates"] and nav["arms"][BASE] == old["arms"][BASE],
            "基础账户日历或路径改变",
        )
        names = [k for k in panel.names() if k != BASE]
        days, base = contribution.weekly_logs(nav, {k: k for k in names})
        guard(days == times and len(prior) == 146, "前两轮时间或增量列数变化")
        columns = {(k, BASE, m): v for (k, m), v in prior.items()}
        lookup = {
            r["arm"]: r
            for r in book["accounts"]
            if r["sample"] == epoch and r["scenario"] == "standard"
        }
        guard(set(lookup) == set(panel.names()), "候选方案不完整")
        for arm, ref in comparisons():
            for mode in CRITICAL:
                key = (arm, ref, mode)
                guard(key not in columns, "复用旧增量列名")
                delta = (
                    base[arm, mode]
                    if ref == BASE
                    else base[arm, mode] - base[ref, mode]
                )
                a, b = (nav["arms"][k][mode] for k in (arm, ref))
                guard(
                    a[0] == b[0] == 100_000_000
                    and abs(delta.sum() - np.log(a[-1] / b[-1])) < 1e-11,
                    "相对周收益无法还原资产比",
                )
                columns[key] = delta
        guard(
            len(columns) == 196
            and len(times) == (152 if epoch == "validation" else 101),
            "周增量范围不完整",
        )
        yield epoch, times, columns


def intervals(book, cfg):
    blocks = cfg["method"]["block_weeks"]
    tests = []
    paths = []
    summary = {}
    passed = {}
    for i, (epoch, dates, fields) in enumerate(_weekly(book)):
        mat = np.column_stack(list(fields.values()))
        guard(np.isfinite(mat).all(), "周对数收益存在非有限值")
        summary[epoch] = []
        means = mat.mean(0)
        for j, (arm, ref, mode) in enumerate(fields):
            if arm in panel.names():
                paths.append(
                    pd.DataFrame(
                        {
                            "week": dates,
                            "epoch": epoch,
                            "arm": arm,
                            "reference": ref,
                            "mode": mode,
                            "log_difference": mat[:, j],
                        }
                    )
                )
        for seed in cfg["account_seeds"]:
            bound, cal = evidence.bounds(mat, cfg["method"], seed + i * 1000)
            summary[epoch].append({"base_seed": seed, "calibration": cal})
            for j, (arm, ref, mode) in enumerate(fields):
                test = {
                    "epoch": epoch,
                    "arm": arm,
                    "reference": ref,
                    "mode": mode,
                    "seed": seed,
                    "current": arm in panel.names(),
                    "weeks": len(dates),
                    "mean": means[j],
                }
                for size in blocks:
                    for tag, v in zip(
                        ("low", "high", "se"), bound[size][j], strict=True
                    ):
                        test[tag + str(size)] = v
                test["pass"] = bool(all(test[f"low{b}"] > 0 for b in blocks))
                tests.append(test)
                key = arm, ref, mode, epoch
                passed[key] = passed.get(key, True) and test["pass"]
    guard(
        len(tests) == 2 * 196 * len(cfg["account_seeds"]) and len(passed) == 2 * 196,
        "联合周检验数不符",
    )
    return passed, summary, pd.DataFrame(tests), pd.concat(paths, ignore_index=True)


def split(a, b):
    """Exact accounting decomposition of a difference, not a counterfactual fill model."""
    guard(
        a["scenario"] == b["scenario"]
        and a["sample"] == b["sample"]
        and a["start_fen"] == b["start_fen"] == 100_000_000,
        "比较时段或本金不同",
    )
    p = a["pnl"]["price_fen"] - b["pnl"]["price_fen"]
    div = a["pnl"]["dividend_fen"] - b["pnl"]["dividend_fen"]
    saved = b["cost_fen"] - a["cost_fen"]
    edge = a["end_fen"] - b["end_fen"]
    guard(
        p + div + saved == edge == a["net_fen"] - b["net_fen"],
        "价差、股息、节费不能还原增量",
    )
    return {
        "price_difference_fen": p,
        "dividend_difference_fen": div,
        "saved_fen": saved,
        "net_difference_fen": edge,
        "before_cost_difference_fen": p + div,
        "fewer_fills": b["fills"] - a["fills"],
        "turnover_change": a["turnover"] - b["turnover"],
        "net": a["total"],
        "baseline": b["total"],
        "won": edge > 0,
        "positive": a["net_fen"] > 0,
        "risk": a["open_within"] and a["upper_within"],
        "pass": edge > 0
        and a["net_fen"] > 0
        and a["open_within"]
        and a["upper_within"],
    }


def budget(book, cfg):
    # Recalculate annual returns and check the original ledger using exact integers.
    ids = {k: k for k in panel.names() if k != BASE}
    core, annual, stress0 = stability.review(book, ids)
    accounts = {(r["sample"], r["arm"], r["scenario"]): r for r in book["accounts"]}
    guard(
        len(accounts) == 84 == len(book["accounts"]) and len(book["windows"]) == 546,
        "账户数不符",
    )
    years = annual.set_index(["factor", "mode", "year"], verify_integrity=True)
    comparison = []
    stress = []
    results = {}
    for arm, ref in comparisons():
        positive = winning = 0
        for y in ["2022", "2023", "2024", "2025", "2026"]:
            a, b = (years.loc[(k, "standard", y)] for k in (arm, ref))
            positive += int(a.net_fen > 0)
            winning += int(
                int(a.net_fen) * int(b.start_fen) > int(b.net_fen) * int(a.start_fen)
            )
        item = {"positive_years": positive, "winning_years": winning, "periods": {}}
        results[arm, ref] = item
        for epoch in DATES:
            nav = book["nav"][epoch]
            pair = {**nav, "arms": {BASE: nav["arms"][ref], arm: nav["arms"][arm]}}
            lost = stability._stress(pair, stability._marks(nav, epoch), arm)
            stress.append({"epoch": epoch, "arm": arm, "reference": ref, **lost})
            info = item["periods"][epoch] = {"drop": lost["drop_week"]}
            for mode in MODES:
                a, b = (accounts[epoch, k, mode] for k in (arm, ref))
                z = split(a, b)
                comparison.append(
                    {"epoch": epoch, "arm": arm, "reference": ref, "mode": mode, **z}
                )
                info[mode] = z["pass"]
        item["account"] = all(p[m] for p in item["periods"].values() for m in CRITICAL)
        item["extra"] = (
            positive >= 4
            and winning >= 4
            and all(p["drop"] and p["prefunded"] for p in item["periods"].values())
        )
        if ref == BASE:
            guard(
                (positive, winning, item["extra"])
                == (
                    core[arm]["positive_years"],
                    core[arm]["winning_years"],
                    core[arm]["stable_extra"],
                ),
                "双重年度及删周诊断结果不一致",
            )
    guard(
        len(stress0) == 26
        and cfg["goals"] == {"max_dd": 0.25, "target": 2, "months": 24},
        "目标变化",
    )
    return results, pd.DataFrame(comparison), pd.DataFrame(stress), annual


def decide(rank, book, stats, cfg):
    tests, cal, increments, paths = intervals(book, cfg)
    checks, difference, stress, annual = budget(book, cfg)
    out = {}
    for k in panel.catalog():
        use = {}
        for e in DATES:
            z = stats[(stats.epoch == e) & (stats.factor == k)]
            guard(
                len(z) == (152 if e == "validation" else 100)
                and z.signal.is_unique
                and z.active.eq(z.used > 0).all(),
                "执行周或启用次数异常",
            )
            use[e] = {
                "weeks": len(z),
                "active": int(z.active.sum()),
                "used": int(z.used.sum()),
                "pass": bool(
                    z.active.sum() >= ceil(len(z) * cfg["mix"]["minimum_coverage"])
                ),
            }
        refs = required(k)
        item = {
            "use": use,
            "references": {},
            "coverage": all(v["pass"] for v in use.values()),
            "rank": rank["passed"][k],
        }
        for ref in refs:
            item["references"][ref] = {
                **checks[k, ref],
                "increment": all(tests[k, ref, m, e] for m in CRITICAL for e in DATES),
            }
        for key in ("account", "increment", "extra"):
            item[key] = all(v[key] for v in item["references"].values())
        item["net"] = item["account"]
        item["account"] = item["coverage"] and item["net"]
        item["stable"] = all(
            item[key] for key in ("coverage", "rank", "account", "increment", "extra")
        )
        out[k] = item
    goal = {}
    for mode in MODES:
        rows = [r for r in book["windows"] if r["arm"] in out and r["scenario"] == mode]
        guard(
            len(rows) == 12 * 13 and all(r["sample"] == "validation" for r in rows),
            "两年对照范围错误",
        )
        goal[mode] = {
            "n": len(rows),
            "doubled": sum(int(r["doubled"]) for r in rows),
            "hits": sum(int(r["hit"]) for r in rows),
            "max": max(r["total"] for r in rows),
        }
    summary = {
        "checks": out,
        "goal": goal,
        "calibration": cal,
        "passed": {
            z: [k for k, v in out.items() if v[z]]
            for z in (
                "coverage",
                "rank",
                "net",
                "account",
                "increment",
                "extra",
                "stable",
            )
        },
    }
    return summary, {
        "differences": difference,
        "stress": stress,
        "annual": annual,
        "increments": increments,
        "paths": paths,
    }
