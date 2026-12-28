"""Only closes and membership known as of a given signal date enter the state."""

import math
from datetime import date

import numpy as np

from features import Market, weekly_indices
from growth.model import score_times
from reconcile import checked
from universe import blocked


def classify(gap, change, breadth, drop, vol, rules):
    checked(
        all(map(math.isfinite, (gap, change, breadth, drop, vol)))
        and 0 <= breadth <= 1
        and 0 <= drop < 1
        and vol >= 0
        and min(gap, change) > -1,
        "invalid market indicator",
    )
    # Ties at a threshold should not depend on the last binary digit of a ratio.
    gap, change, breadth, drop, vol = (round(x, 12) for x in (gap, change, breadth, drop, vol))
    if drop >= rules["drawdown"]:
        return "stress", "peak"
    if change <= -rules["shock_loss"] and vol >= rules["high_vol"]:
        return "stress", "volatile"
    if gap > 0 and change > 0 and breadth >= rules["wide"]:
        return "rise", "aligned_up"
    if gap < 0 and change < 0 and breadth <= rules["narrow"]:
        return "fall", "aligned_down"
    return "mixed", "divided"


def indicators(index, closes, spec):
    """A price index vector and a time-by-stock matrix, both ending on the signal."""
    r = spec["rules"]
    n, short, window = r["trend"], r["short"], r["breadth"]
    x = np.asarray(index, dtype=float)
    stocks = np.asarray(closes, dtype=float)
    checked(
        x.shape == (n,)
        and n > short
        and n >= window
        and stocks.ndim == 2
        and stocks.shape[0] == window
        and r["min_eligible"] <= stocks.shape[1] <= 300
        and np.isfinite(x).all()
        and (x > 0).all()
        and np.isfinite(stocks).all()
        and (stocks > 0).all(),
        "insufficient or invalid closing history",
    )
    level, mean = float(x[-1]), float(x.mean())
    gap = level / mean - 1
    change = float(level / x[-short - 1] - 1)
    returns = x[-short:] / x[-short - 1 : -1] - 1
    vol = float(returns.std(ddof=1) * math.sqrt(r["years_sessions"]))
    high = float(x[-window:].max())
    drop = 1 - level / high
    above = int((stocks[-1] > stocks.mean(axis=0) * (1 + 1e-12)).sum())
    count = int(stocks.shape[1])
    breadth = above / count
    state, reason = classify(gap, change, breadth, drop, vol, r)
    return dict(
        level=level,
        mean=mean,
        gap=gap,
        change=change,
        vol=vol,
        high=high,
        drop=drop,
        above=above,
        eligible=count,
        breadth=breadth,
        state=state,
        reason=reason,
        cap=spec["states"][state]["cap"],
    )


def observe(m, day, spec):
    """No planned changes to next week's constituents enter market breadth."""
    p = m.panel
    checked(day in p.t and not blocked(day), "unavailable signal date")
    t = p.t[day]
    r = spec["rules"]
    names = m.universe.members(day, day)
    checked(len(set(names)) == len(names) == 300, "incomplete constituent list")
    cols = [p.j[c] for c in names]
    checked(t >= m.cfg["min_history"] and (p.c[t, cols] > 0).all(), "missing member quote")
    ids = p.eligible(t, names, m.cfg)
    dates = m.days[t + 1 - r["trend"] : t + 1]
    # reindex leaves missing prices invalid. Never fill a gap with a later close.
    series = m.index["000300"].reindex(dates).to_numpy()
    sl = slice(t + 1 - r["breadth"], t + 1)
    values = p.c[sl, ids] * p.factor[sl, ids]
    return dict(signal=day, **indicators(series, values, spec))


def history(m, spec):
    days = m.days
    checked(days[-1] == "2024-12-31", "development history only")
    result = []
    for t in score_times(m):
        row = observe(m, days[t], spec)
        row["execute"] = days[t + 1]
        result.append(row)
    checked(len(result) == 408, "unexpected number of weekly states")
    return result


def snapshot(spec):
    """Separate, already observed V1 material. Never used by history or the learner."""
    m = Market("all")
    complete = set(weekly_indices(m.all_days))
    day = next(d for i, d in reversed(list(enumerate(m.days))) if i in complete)
    checked(date.fromisoformat(day) <= date.fromisoformat(m.last), "incomplete observation")
    return dict(
        **observe(m, day, spec),
        through=m.last,
        kind="observation_only",
        source=m.manifest["snapshot"],
    )
