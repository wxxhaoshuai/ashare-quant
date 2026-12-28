"""One diagnostic gate. Reuse the original day-ahead ETF ledger and all unchanged targets."""

from statistics import median

import pandas as pd

import etf
import quxian as q
from growth.design import design
from growth.goals import calendar_trials, track
from reconcile import checked


def gated(signals, by_date):
    filtered = {}
    previous = 0
    for day, level in signals.items():
        b = by_date[day]
        if level > previous and (
            5 * b["up"] < 2 * b["n"] or 5 * b["above20"] < 2 * b["n"]
        ):
            level = previous
        previous = filtered[day] = level
    return filtered


def compare(history):
    by_date = {r["date"]: r for r in history}
    df = etf.prices()
    divs = etf.actions(df)
    study, x, _ = q.inputs(df)
    cfg = {**design(), "first": q.FIRST}
    days = df.index.tolist()
    full, trials = calendar_trials(days, cfg)
    checked(len(trials) == 25 and full.last == q.LAST, "wrong calendar")
    adv = df.amount.rolling(20).mean()
    tape = [
        (
            d,
            days[i - 1],
            int(df.close.iloc[i - 1]),
            int(df.open.iloc[i]),
            int(df.preclose.iloc[i]),
            int(df.close.iloc[i]),
            etf.fen(float(adv.iloc[i - 1]) * etf.CONFIGURATION["max_order_adv"]),
            False,
        )
        for i, d in enumerate(days)
        if q.FIRST <= d <= q.LAST
    ]
    baseline = pd.read_csv(q.FOLDER / "accounts.csv").set_index(
        ["rule", "scenario", "key"]
    )
    results = []
    daily = []
    for rule in ("tier", "and"):
        for trial in [full, *trials]:
            original = q.levels(study, x, trial, rule)
            limited = gated(original, by_date)
            for scale, case in [(1, "standard"), (2, "double")]:
                pair = {}
                for arm, signals in (("base", original), ("gate", limited)):
                    ledger = q.simulate(tape, divs, trial, rule, scale, signals)
                    q.audit(ledger, df, divs, trial, scale, False)
                    stats = track(
                        [trial.anchor, *ledger.date],
                        [etf.CAPITAL, *ledger.equity],
                        cfg["goal"],
                        full=trial == full,
                    )
                    if arm == "base":
                        old = baseline.loc[(rule, case, trial.key)]
                        checked(
                            old.end_fen == stats["end_fen"]
                            and old.fee_fen == ledger.fee.sum()
                            and abs(old.drawdown - stats["drawdown"]) < 1e-12,
                            "baseline drift",
                        )
                    pair[arm] = ledger
                    results.append(
                        {
                            "rule": rule,
                            "case": case,
                            "arm": arm,
                            "key": trial.key,
                            "first": trial.first,
                            "last": trial.last,
                            "total": stats["total"],
                            "drawdown": stats["drawdown"],
                            "hit": stats.get("hit"),
                            "exposure": float((ledger.market / ledger.equity).mean()),
                            "fee": int(ledger.fee.sum()) / 100,
                            "trades": int(ledger.filled.ne(0).sum()),
                            "end_fen": stats["end_fen"],
                        }
                    )
                if trial == full:
                    for a, b in zip(
                        pair["base"].itertuples(),
                        pair["gate"].itertuples(),
                        strict=True,
                    ):
                        signal = by_date[a.signal]
                        daily.append(
                            {
                                "rule": rule,
                                "case": case,
                                "day": a.date,
                                "signal": a.signal,
                                "rising": signal["ratio"],
                                "ma20": signal["ma20"],
                                "base_pct": a.target_pct,
                                "gate_pct": b.target_pct,
                                "base_fen": a.equity,
                                "gate_fen": b.equity,
                                "base_filled": a.filled,
                                "gate_filled": b.filled,
                            }
                        )
    summary = []
    for case in ("standard", "double"):
        for rule in ("tier", "and"):
            group = [r for r in results if r["case"] == case and r["rule"] == rule]
            baseline_windows = [
                r for r in group if r["arm"] == "base" and r["key"] != "full"
            ]
            for arm in ("base", "gate"):
                whole, *windows = [r for r in group if r["arm"] == arm]
                diffs = [
                    a["total"] - b["total"]
                    for a, b in zip(windows, baseline_windows, strict=True)
                ]
                count = sum(
                    r["base_pct"] > r["gate_pct"]
                    for r in daily
                    if r["rule"] == rule and r["case"] == case
                )
                summary.append(
                    dict(
                        **whole,
                        hits=sum(r["hit"] for r in windows),
                        positive=sum(r["total"] > 0 for r in windows),
                        better=sum(v > 0 for v in diffs),
                        worse=sum(v < 0 for v in diffs),
                        median_delta=median(diffs),
                        lower_days=count if arm == "gate" else 0,
                    )
                )
    return summary, results, daily
