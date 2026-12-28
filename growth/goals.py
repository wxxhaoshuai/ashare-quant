"""Two-year trials start with cash. No rebasing an existing position or resetting a running peak."""

from dataclasses import asdict, dataclass
from decimal import Decimal
from math import sqrt
from statistics import median

import numpy as np
import pandas as pd

from reconcile import checked


@dataclass(frozen=True)
class Trial:
    key: str
    anchor: str
    first: str
    last: str
    fixed: bool


def calendar_trials(days, cfg):
    start = next(i for i, d in enumerate(days) if d >= cfg["first"])
    finish = days.index(cfg["last"])
    checked(start > 0 and finish > start, "need a preceding close")
    period = days[start - 1 : finish + 1]
    month_ends = {d[:7]: d for d in period}
    months = list(month_ends)
    expected = pd.period_range(months[0], months[-1], freq="M").astype(str).tolist()
    checked(months == expected and period[0] == month_ends[months[0]], "incomplete monthly calendar")
    horizon = cfg["goal"]["months"]
    next_day = dict(zip(period[:-1], period[1:], strict=True))
    trials = []
    for i in range(len(months) - horizon):
        anchor = month_ends[months[i]]
        last = month_ends[months[i + horizon]]
        trials.append(Trial(months[i + 1], anchor, next_day[anchor], last, i % horizon == 0))
    return Trial("full", period[0], period[1], period[-1], False), trials


def profile(dates, amounts, goal):
    """Integer fen for accounts. Limit comparisons do not round displayed percentages."""
    v = np.asarray(amounts)
    checked(
        len(v) == len(dates) and len(v) > 1 and np.isfinite(v).all() and (v > 0).all(),
        "invalid equity series",
    )
    checked(all(a < b for a, b in zip(dates[:-1], dates[1:], strict=True)), "dates out of order")
    peaks = np.maximum.accumulate(v)
    losses = peaks - v
    drawdowns = losses / peaks
    trough = int(drawdowns.argmax())
    peak = int(v[: trough + 1].argmax())
    high = int(v.argmax())
    barrier = v[0] * goal["multiple"]
    hits = np.flatnonzero(v >= barrier)
    threshold = Decimal(str(goal["max_drawdown"]))
    within = Decimal(str(losses[trough])) <= threshold * Decimal(str(peaks[trough]))
    finished = bool(v[-1] >= barrier)
    first_break = np.flatnonzero(drawdowns > float(threshold))
    return dict(
        total=float(v[-1] / v[0] - 1),
        max_gain=float(v[high] / v[0] - 1),
        high_day=dates[high],
        drawdown=float(drawdowns[trough]),
        peak=dates[peak],
        trough=dates[trough],
        breach=dates[first_break[0]] if len(first_break) else None,
        touch=dates[hits[0]] if len(hits) else None,
        within=within,
        doubled=finished,
        hit=finished and within,
    )


def benchmark_row(m, trial, cfg):
    prices = m.index.loc[trial.anchor : trial.last, "H00300"]
    checked(prices.index[0] == trial.anchor and prices.index[-1] == trial.last, "benchmark dates")
    # CSI points are quoted in hundredths. Read index levels, never add compounded dividends again.
    v = (prices.to_numpy() * 100).round().astype(np.int64)
    r = profile(prices.index.tolist(), v, cfg["goal"])
    return dict(**asdict(trial), **r)


def track(dates, equity, goal, *, full=False):
    r = profile(dates, equity, goal)
    changes = np.diff(equity) / np.asarray(equity[:-1])
    years = (
        (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.2425
        if full
        else goal["months"] / 12
    )
    r.update(
        start_fen=int(equity[0]),
        end_fen=int(equity[-1]),
        cagr=float((1 + r["total"]) ** (1 / years) - 1),
        volatility=float(changes.std(ddof=1) * sqrt(244)) if len(changes) > 1 else 0.0,
    )
    if full:
        # An eight-year crossing is not evidence of a 24-month success.
        for k in ("doubled", "hit", "touch"):
            del r[k]
    return r


def summary(rows, full):
    fixed = [r for r in rows if r["fixed"]]
    checked(
        len(fixed) == 4 and len(rows) == 73 and len(set(r["key"] for r in rows)) == 73,
        "wrong restart count",
    )
    checked(all(r["hit"] == (r["within"] and r["doubled"]) for r in rows), "inconsistent goal labels")
    values = [r["total"] for r in rows]
    n_hit = sum(r["hit"] for r in rows)
    n_fixed = sum(r["hit"] for r in fixed)
    return dict(
        n=len(rows),
        hits=n_hit,
        months_touched=sum(bool(r["touch"]) for r in rows),
        finished=sum(r["doubled"] for r in rows),
        wins=sum(v > 0 for v in values),
        loss_count=sum(v < 0 for v in values),
        within=sum(r["within"] for r in rows),
        fixed_hits=n_fixed,
        fixed_n=len(fixed),
        median=median(values),
        median_dd=median(r["drawdown"] for r in rows),
        best=max(rows, key=lambda r: r["total"])["key"],
        worst=min(rows, key=lambda r: r["total"])["key"],
        worst_dd=max(r["drawdown"] for r in rows),
        full_within=full["within"],
        replicated=full["within"] and n_fixed == len(fixed),
        all_windows=full["within"] and n_hit == len(rows),
    )
