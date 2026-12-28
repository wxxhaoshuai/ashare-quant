"""Paired cost/risk evidence and non-overlapping open-to-open P&L attribution."""

from fractions import Fraction
from itertools import product
from statistics import median

import numpy as np
import pandas as pd

from adapt import ARMS, BOOKS, CAPITAL, LOOP, MODES, PANEL, PLAN, SAMPLES, STATES
from adapt.ledger_review import quotes
from alpha import contribution, validation
from alpha.common import guard, read
from alpha.periods import annual
from growth.trade import read_account


def index(book):
    lookup = {(r["sample"], r["arm"], r["scenario"]): r for r in book["accounts"]}
    guard(
        len(lookup) == len(book["accounts"])
        and set(lookup) == set(product(SAMPLES, ARMS, MODES)),
        "连续账目重复或缺失",
    )
    return lookup


def paired(book, plan):
    by = index(book)
    refs = plan["refs"]
    cfg = plan["method"]
    rows, draws, comparisons = [], [], []
    for sample in SAMPLES:
        nav = book["nav"][sample]
        days, diffs = contribution.weekly_logs(nav, {k: k for k in ARMS})
        pairs = [(k, b, m) for k in LOOP for b in refs[k] for m in MODES[:2]]
        guard(len(set(pairs)) == len(pairs) == 46, "对照数变化")
        mat = np.column_stack([diffs[k, m] - diffs[b, m] for k, b, m in pairs])
        guard(np.isfinite(mat).all(), "对照出现无效收益")
        for col, (k, b, m) in enumerate(pairs):
            a = by[sample, k, m]
            base = by[sample, b, m]
            guard(
                abs(np.sum(mat[:, col]) - np.log(a["end_fen"] / base["end_fen"]))
                < 1e-11,
                "累计差与逐周差不符",
            )
            rows.extend(
                {
                    "sample": sample,
                    "week": day,
                    "arm": k,
                    "reference": b,
                    "scenario": m,
                    "log_diff": v,
                }
                for day, v in zip(days, mat[:, col], strict=True)
            )
        for seed, block in product(cfg["seeds"], cfg["block_weeks"]):
            lo, hi, error, meta = validation.bootstrap(mat, block, cfg, seed + block)
            guard(
                meta["effective"] == len(pairs) and not meta["undefined"],
                "重抽样本不足",
            )
            for j, (k, b, m) in enumerate(pairs):
                draws.append(
                    {
                        "sample": sample,
                        "arm": k,
                        "reference": b,
                        "scenario": m,
                        **meta,
                        "mean": float(mat[:, j].mean()),
                        "lower": lo[j],
                        "upper": hi[j],
                        "se": error[j],
                    }
                )
        marks = [0] + [nav["dates"].index(day) for day in days]
        guard(
            len(days) == len(set(days)) and marks[-1] + 1 == len(nav["dates"]),
            "自然周边界错位",
        )
        moves = {}
        for k in ARMS:
            curve = nav["arms"][k]["standard"]
            moves[k] = [
                Fraction(curve[i], curve[j])
                for i, j in zip(marks[1:], marks[:-1], strict=True)
            ]
        for k in LOOP:
            own = moves[k]
            r = by[sample, k, "standard"]
            total = Fraction(r["end_fen"], CAPITAL)
            for b in refs[k]:
                ratio = [v / t for v, t in zip(own, moves[b], strict=True)]
                excess = Fraction(r["end_fen"], by[sample, b, "standard"]["end_fen"])
                lo = [
                    a["lower"]
                    for a in draws
                    if (a["sample"], a["arm"], a["reference"]) == (sample, k, b)
                ]
                guard(len(lo) == 18, "缺少分块下界")
                comparisons.append(
                    {
                        "sample": sample,
                        "arm": k,
                        "reference": b,
                        "worst_lower": min(lo),
                        "all_positive": min(lo) > 0,
                        "best_week": days[own.index(max(own))],
                        "net_without_best": float(total / max(own) - 1),
                        "positive_without_best": total > max(own),
                        "best_excess_week": days[ratio.index(max(ratio))],
                        "relative_without_best": float(excess / max(ratio) - 1),
                        "beats_without_best": excess > max(ratio),
                        **{
                            m: by[sample, k, m]["end_fen"] - by[sample, b, m]["end_fen"]
                            for m in MODES
                        },
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(draws), pd.DataFrame(comparisons)


def summarize(book, comparisons):
    lookup = index(book)
    windows = {}
    for k, m in product(ARMS, MODES):
        trial = sorted(
            [a for a in book["windows"] if (a["arm"], a["scenario"]) == (k, m)],
            key=lambda a: a["key"],
        )
        fixed = [a for a in trial if a["fixed"]]
        hits = [a for a in trial if a["qualified"]]
        active = lookup["dev", k, m]
        guard(
            len(trial) == len({a["key"] for a in trial}) == 73
            and [a["key"] for a in fixed]
            == ["2017-01", "2019-01", "2021-01", "2023-01"]
            and all(
                a["sample"] == "dev"
                and a["start_fen"] == CAPITAL
                and a["qualified"] == (a["end_fen"] >= 2 * CAPITAL and a["open_within"])
                for a in trial
            )
            and active["disjoint_n"] == 4
            and len(hits) == active["hits"],
            "两年起点或目标定义错误",
        )

        def extreme(fn, trial=trial):
            a = fn(trial, key=lambda r: r["end_fen"])
            return {
                "key": a["key"],
                "total": a["total"],
                "open_dd": a["open_dd"],
                "upper": a["upper"],
            }

        windows.setdefault(k, {})[m] = {
            "hits": len(hits),
            "fixed_hits": sum(a["qualified"] for a in fixed),
            "hit_months": [a["key"] for a in hits],
            "losses": sum(a["end_fen"] < CAPITAL for a in trial),
            "best": extreme(max),
            "worst": extreme(min),
            "median": median(a["total"] for a in trial),
            "missed": sum(
                a["end_fen"] >= 2 * CAPITAL and not a["open_within"] for a in trial
            ),
            "breaches": sum(not a["open_within"] for a in trial),
            "fixed": [a["qualified"] for a in fixed],
            **{j: active[j] for j in ("disjoint", "conservative_hits", "cash_hits")},
        }
    gates = {}
    for k in LOOP:
        rel = comparisons.loc[comparisons.arm.eq(k)]
        controls = [lookup[s, k, m] for s, m in product(SAMPLES, MODES)]
        checks = {
            "positive": all(row["end_fen"] > CAPITAL for row in controls),
            "risk_open": all(row["open_within"] for row in controls),
            "risk_envelope": all(row["upper_within"] for row in controls),
            "beats": bool((rel[list(MODES)] > 0).all().all()),
            "remove": bool(
                rel.positive_without_best.all() and rel.beats_without_best.all()
            ),
            "confidence": bool(rel.all_positive.all()),
        }
        stable = all(checks.values())
        fixed = all(windows[k][m]["fixed_hits"] == 4 for m in MODES)
        gates[k] = {
            **checks,
            "fixed": fixed,
            "stable": stable,
            "target": stable and fixed,
        }
    return {
        "gates": gates,
        "windows": windows,
        "stable": [k for k in gates if gates[k]["stable"]],
        "target": [k for k in gates if gates[k]["target"]],
        "trade": False,
        "promote": False,
    }


def intervals(folder, row, decisions, opens):
    """No overnight gap credited to a decision that could not yet have executed."""
    book = read_account(folder, names=["holdings", "nav", "orders", "schedule"])
    t = pd.DataFrame(book["schedule"]).set_index("date")
    nav = pd.DataFrame(book["nav"]).set_index("date")
    holdings = pd.DataFrame(book["holdings"])
    orders = pd.DataFrame(book["orders"])
    w = decisions.set_index("execute").reindex(t.index)
    guard(
        len(w) == len(decisions)
        and w.signal.equals(t.signal)
        and w.cap.equals(t.cap)
        and np.array_equal(t.exposure, np.minimum(t.budget, t.cap))
        and not t.exiting.any(),
        "仓位决定或日历不一致",
    )
    keys = pd.MultiIndex.from_frame(holdings[["date", "code"]])
    px = opens.reindex(keys).to_numpy()
    guard(np.isfinite(px).all() and (px > 0).all(), "持仓缺失开盘价")
    value = (
        (holdings.shares * px)
        .groupby(holdings.date)
        .sum()
        .reindex(t.index, fill_value=0)
    )
    fees = orders[["commission", "transfer", "stamp", "impact"]].sum(axis=1)
    trade = orders.assign(
        cost=fees,
        deal=orders.filled.ne(0).astype(int),
        amount=orders.filled.abs() * orders.price,
    )
    money = (
        trade.groupby("date")[["cost", "deal", "amount"]]
        .sum()
        .reindex(t.index, fill_value=0)
    )
    starts = (
        value + money.cost + nav.loc[t.index, "cash"] + nav.loc[t.index, "receivable"]
    ).astype("int64")
    ends = starts.shift(-1, fill_value=int(nav.equity.iloc[-1]))
    net = ends - starts
    guard(
        starts.iloc[0] == CAPITAL
        and int(net.sum()) == row["net_fen"]
        and int(money.cost.sum()) == row["cost_fen"]
        and int(money.deal.sum()) == row["fills"]
        and t.index.is_monotonic_increasing
        and t.index.is_unique,
        "开盘到账或费用归因有误",
    )
    dates = np.array(t.index)
    out = w[
        [
            "sample",
            "arm",
            "signal",
            "state",
            "original",
            "cap",
            *["price", "combined", "leader", "defensive"],
        ]
    ].copy()
    out["scenario"] = row["scenario"]
    out["until"] = [*dates[1:], nav.index[-1]]
    out["ending_mark"] = ["open"] * (len(out) - 1) + ["close"]
    out["prior_fen"] = t.prior_equity
    out["start_fen"] = starts
    out["end_fen"] = ends
    out["net_fen"] = net
    out["net"] = net / starts
    out["cost_fen"] = money.cost
    out["traded_fen"] = money.amount
    out["requested"] = t.planned_orders
    out["fills"] = money.deal
    out["budget"] = t.budget
    out["exposure"] = t.exposure
    out["actual"] = nav.loc[t.index, "market"] / nav.loc[t.index, "equity"]
    out["limited"] = t.cap < t.budget
    out["transition"] = w.state.ne(w.state.shift()) & w.state.shift().notna()
    guard(
        out.notna().all().all()
        and set(out.state) <= set(STATES)
        and 0 < out["net"].min() + 1
        and abs(np.log1p(out.net).sum() - np.log1p(row["total"])) < 1e-11,
        "归因未对齐连续收益",
    )
    return out.rename_axis("execute").reset_index()


def groups(periods):
    # The average interval includes holidays and a potentially short final period.
    parts = []
    for (s, k, m, state), g in periods.groupby(
        ["sample", "arm", "scenario", "state"], sort=False
    ):
        match = periods[
            (periods["sample"] == s)
            & (periods.scenario == m)
            & (periods.arm == "equal")
            & (periods.state == state)
        ]
        guard(g.execute.tolist() == match.execute.tolist(), "同一状态的估值日期不一致")
        diff = g.net.to_numpy() - match.net.to_numpy()
        parts.append(
            {
                "sample": s,
                "arm": k,
                "scenario": m,
                "state": state,
                "count": len(g),
                "win": int((g.net > 0).sum()),
                "avg": g.net.mean(),
                "median": g.net.median(),
                "log_contribution": np.log1p(g.net).sum(),
                "vs_equal_avg": float(diff.mean()),
                "vs_equal_wins": int((diff > 0).sum()),
                "net_fen": int(g.net_fen.sum()),
                "cost_fen": int(g.cost_fen.sum()),
                "exposure": g.exposure.mean(),
                "actual": g.actual.mean(),
                "changes": int(g.transition.sum()),
                "limited": int(g.limited.sum()),
                "rejected": int(g.requested.sum() - g.fills.sum()),
                "turnover_fen": int(g.traded_fen.sum()),
            }
        )
    return pd.DataFrame(parts)


def results(book, root=BOOKS):
    weekly, draws, comparisons = paired(book, read(PLAN))
    summary = summarize(book, comparisons)
    decisions = pd.read_parquet(PANEL / "decisions.parquet")
    lookup = index(book)
    years, items = [], []
    for s in SAMPLES:
        opens = (
            quotes(s)
            .select(["date", "code", "open"])
            .to_pandas()
            .set_index(["date", "code"])
            .open
        )
        for k, m in product(ARMS, MODES):
            row = lookup[s, k, m]
            sig = decisions[(decisions["sample"] == s) & (decisions.arm == k)]
            items.append(intervals(root / s / k / m, row, sig, opens))
            years.extend(
                {"sample": s, "arm": k, "scenario": m, **a}
                for a in annual(row, book["nav"][s])
            )
    episodes = pd.concat(items, ignore_index=True)
    guard(
        len(episodes) == 508 * len(ARMS) * len(MODES)
        and len(years) == 10 * len(ARMS) * len(MODES),
        "连续账户遗漏",
    )
    return summary, {
        "weekly": weekly,
        "draws": draws,
        "comparisons": comparisons,
        "annual": pd.DataFrame(years),
        "episodes": episodes,
        "regimes": groups(episodes),
    }
