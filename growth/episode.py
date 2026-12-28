"""Post-hoc description of *successful* overlapping starts. No signal, trading or selection here."""

from itertools import combinations
from statistics import median

import numpy as np
import pandas as pd

from growth import CACHE, cashout
from growth.collect import checked_file
from growth.trade import read_account
from reconcile import checked


def common_window(rows, details):
    """Require all accounts to have started, with no exit executed through the end close."""
    if len(rows) < 2:
        return None
    left = max(r["anchor"] for r in rows)
    right = min(details.get(r["key"], {}).get("signal", r["last"]) for r in rows)
    return (left, right) if left < right else None


def pair_statistics(values, weights):
    """Observed portfolio returns and the smaller of the two weights in every long position."""
    n, length = values.shape
    checked(n >= 2 and length > 2 and weights.shape[:2] == (n, length - 1), "paired dates")
    checked(
        np.isfinite(values).all()
        and (values > 0).all()
        and np.isfinite(weights).all()
        and (weights >= 0).all()
        and (weights.sum(axis=2) <= 1 + 1e-12).all(),
        "bad overlap balances",
    )
    returns = np.diff(values, axis=1) / values[:, :-1]
    correlations = []
    overlaps = []
    for left, right in combinations(range(n), 2):
        a, b = returns[left], returns[right]
        if min(a.std(), b.std()) > 1e-12:
            correlations.append(float(np.corrcoef(a, b)[0, 1]))
        shared = np.minimum(weights[left], weights[right]).sum(axis=1)
        # An independent identity also checks the denominator when cash is present.
        dist = np.abs(weights[left] - weights[right]).sum(axis=1)
        exposure = (weights[left] + weights[right]).sum(axis=1)
        checked(np.allclose(2 * shared, exposure - dist, rtol=0, atol=1e-12), "overlap mismatch")
        overlaps.append(float(shared.mean()))
    return dict(
        pairs=len(overlaps),
        corr_pairs=len(correlations),
        correlation=median(correlations) if correlations else None,
        common_equity=median(overlaps),
    )


def evaluate_group(directory, q, hits, index):
    lookup = {r["key"]: r for r in q["trials"]}
    rows = [lookup[k] for k in hits]
    checked(
        len(rows) == len(set(hits)) and all(r["hit"] and r["total"] >= 1.0 for r in rows),
        "unqualified comparison",
    )
    bounds = common_window(rows, q["details"])
    result = dict(hits=hits, interval=None)
    if bounds is None:
        return result
    a, b = bounds
    ref = index.loc[a:b]
    dates = ref.index.tolist()
    checked(dates[0] == a and dates[-1] == b and len(dates) > 2, "overlap sessions")
    values = []
    totals = []
    positions = []
    codes = set()
    details = []
    date_id = {day: i for i, day in enumerate(dates[1:])}
    for row in rows:
        trial = row["key"]
        book = read_account(directory, trial, names=["nav", "holdings"])
        nav = {row["anchor"]: row["start_fen"]}
        nav.update((d["date"], d["equity"]) for d in book["nav"])
        money = [nav[d] for d in dates]
        pnl = money[-1] - money[0]
        profit = row["end_fen"] - row["start_fen"]
        entries = [r for r in book["holdings"] if r["date"] in date_id]
        positions.append(entries)
        codes.update(r["code"] for r in entries)
        totals.append([r["market"] for r in book["nav"] if r["date"] in date_id])
        details.append(
            dict(
                key=trial,
                period_pnl_fen=pnl,
                net_profit_fen=profit,
                period_share=pnl / profit,
                period_gain=money[-1] / money[0] - 1,
            )
        )
        values.append(money)
    code_id = {k: i for i, k in enumerate(sorted(codes))}
    holdings = np.zeros((len(rows), len(dates) - 1, len(codes)), dtype=np.int64)
    for i, entries in enumerate(positions):
        for r in entries:
            t, j = date_id[r["date"]], code_id[r["code"]]
            checked(holdings[i, t, j] == 0 and r["value"] > 0, "duplicate holdings in account")
            holdings[i, t, j] = r["value"]
    checked(np.array_equal(holdings.sum(axis=2), np.asarray(totals)), "aggregate market value")
    values = np.asarray(values, dtype=np.int64)
    weights = holdings / values[:, 1:, None]
    paired = pair_statistics(values, weights)
    normalized = values / values[:, 0, None] - 1
    result["interval"] = dict(
        anchor=a,
        first=dates[1],
        last=b,
        sessions=len(dates) - 1,
        share=median(r["period_share"] for r in details),
        benchmark=float(ref.iloc[-1] / ref.iloc[0] - 1),
        gain=median(r["period_gain"] for r in details),
        accounts=details,
        **paired,
        band=dict(
            low=normalized.min(axis=0).tolist(),
            high=normalized.max(axis=0).tolist(),
            middle=np.median(normalized, axis=0).tolist(),
            index=(ref.to_numpy() / ref.iloc[0] - 1).tolist(),
        ),
    )
    return result


def calculate(folder, study, plan):
    index = pd.read_parquet(checked_file(CACHE / "benchmarks.parquet"))["H00300"]
    results = {}
    for bucket, arms in cashout.comparisons(plan).items():
        for spec in arms:
            name = spec["id"]
            results[name] = {}
            for mode in plan["scenarios"]:
                q = study["goal_exit"]["results"][name][mode]
                hits = study["open_risk"][name][mode]["exit_test"]["hits"]
                results[name][mode] = evaluate_group(folder / bucket / name / mode, q, hits, index)
    return dict(
        id=folder.name,
        results=results,
        after_selection=True,
        applied=False,
        explanation="只观察尝试退出后期末翻倍且开收盘回撤合格的两年账户。各组分别从最晚账户的期初收盘到最早退出信号日或到期日收盘。期间净损益除以两年最终净利润，取账户中位数。每对账户每日逐股取占总权益的较小比重并加总，不计共同现金，先取各交易日平均再取所有配对的中位数。相关系数使用同一期间的收盘日收益，取有定义配对的中位数。收益带上下沿和中线为每日归一化累计收益的最大值、最小值和中位数，不是可交易组合。属于事后描述，未用于选股、调仓或资格判定。",
    )
