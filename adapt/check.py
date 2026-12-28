"""Independent verification of the five-day clock and all style decisions.

The training loop consumes completed weeks from an ordered queue. It does not
call any production allocation code or use saved training weights.
"""

from collections import Counter, deque
from math import exp, fsum, sqrt
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from adapt import ARMS, EXPERTS, KEYS, PLAN, STATES
from alpha.common import guard, read, sha
from flow.accounts import FIELDS
from p0 import R1

META = [*FIELDS, "sample"]
MARKET = ["gap", "change", "breadth", "drop", "vol"]
TARGET = [*KEYS, "epoch", "end5", "reject5", "observed5", "y5"]
TARGET_SHA = "2b6c858ed7bd15d16db35835adc78660bf42477f7c3914cb2e26a43888fbb95f"
SPECS = {
    "rise": ((20, 20, 50, 10), 0.98),
    "mixed": ((40, 30, 10, 20), 0.85),
    "repair": ((40, 25, 25, 10), 0.85),
    "fall": ((20, 20, 5, 55), 0.65),
    "stress": ((15, 15, 5, 65), 0.4),
}
EPOCHS = {
    "train": ("2017-01-01", "2021-12-31"),
    "validation": ("2022-01-01", "2024-12-31"),
    "recent": ("2025-01-01", "2026-12-11"),
}


def _inputs(raw, targets, scored):
    cfg = read(PLAN)
    guard(
        tuple(cfg["experts"]) == EXPERTS == ("price", "combined", "leader", "defensive")
        and cfg["rules"]
        == {k: {"points": list(p), "cap": c} for k, (p, c) in SPECS.items()}
        and set(STATES) == set(SPECS)
        and cfg["learner"]
        == {
            "lookback": 156,
            "minimum": 26,
            "prior": 26,
            "gain": 10,
            "equal_floor": 0.2,
            "min_coverage": 0.8,
        },
        "检查器与研究登记不同",
    )
    cols = set(META + list(ARMS) + [k + "_cap" for k in ARMS])
    guard(
        all(f.columns.is_unique for f in (raw, targets, scored))
        and set(raw) == {*META, *EXPERTS, "state", *MARKET}
        and set(scored) == cols
        and set(TARGET) <= set(targets)
        and len(raw) == len(scored) == len(targets) + 300 == 146539
        and not raw.isna().any(axis=None)
        and not raw.duplicated(KEYS).any()
        and raw.signal.is_monotonic_increasing
        and np.isfinite(raw[[*EXPERTS, *MARKET]].to_numpy()).all()
        and np.isfinite(scored[list(cols - set(META))].to_numpy()).all(),
        "评分列或样本范围不一致",
    )
    guard(
        raw[META].reset_index(drop=True).equals(scored[META].reset_index(drop=True))
        and raw.iloc[:-300][KEYS]
        .reset_index(drop=True)
        .equals(targets[KEYS].reset_index(drop=True))
        and raw["sample"].value_counts().to_dict()
        == {"dev": 116541, "recent": 29698, "snapshot": 300}
        and raw.iloc[:116541]["sample"].eq("dev").all()
        and raw.iloc[116541:-300]["sample"].eq("recent").all()
        and raw.iloc[-300:]["sample"].eq("snapshot").all()
        and raw.iloc[-300:].signal.eq("2026-12-25").all()
        and raw.iloc[-300:].execute.eq("").all()
        and raw.signal.nunique() == 509,
        "历史和观察名单、周序或关键字段变化",
    )
    path = R1 / "labels.parquet"
    guard(sha(path) == TARGET_SHA, "五日标签指纹变化")
    original = pd.read_parquet(path, columns=TARGET)
    guard(
        original.loc[original.epoch.ne("snapshot")]
        .reset_index(drop=True)
        .equals(targets[TARGET].reset_index(drop=True)),
        "五日标签与原档案不一致",
    )


def _reasons(code, day, opening, prev, st, buy):
    """Compute ledger-model limits directly in fen, including half-up rounding."""
    pct = np.where(
        np.char.startswith(code, "sh.688")
        | np.char.startswith(code, "sh.689")
        | (np.char.startswith(code, "sz.30") & (day >= "2020-08-24")),
        20,
        np.where(st & (day < "2026-07-06"), 5, 10),
    )
    p = prev.astype(np.int64)
    lo = np.minimum((p * (100 - pct) + 50) // 100, p - 1)
    hi = np.maximum((p * (100 + pct) + 50) // 100, p + 1)
    return np.select(
        [
            (opening <= 0) | (prev <= 0),
            (opening < lo) | (opening > hi),
            st & buy,
            opening == (hi if buy else lo),
        ],
        [
            "no_open",
            "special_price_rule",
            "risk_warning",
            "limit_up" if buy else "limit_down",
        ],
        default="",
    )


def _prices(frame, labels, panel):
    """Rebuild the five-day observations, including missing and blocked sides."""
    date = np.array(panel.days)
    t, j = frame.t.to_numpy(), frame.j.to_numpy()
    start, end = t + 1, t + 6
    guard(
        panel.days == sorted(set(panel.days))
        and len(labels) == len(frame)
        and t.min() >= 0
        and start.max() < len(date)
        and j.min() >= 0
        and j.max() < len(panel.codes)
        and np.array_equal(date[t], frame.signal)
        and np.array_equal(date[start], frame.execute)
        and np.array_equal(panel.codes[j], frame.code),
        "行情代码或开盘日期不一致",
    )
    first = date[start]
    last = date[np.minimum(end, len(date) - 1)]
    valid = np.zeros(len(frame), dtype=bool)
    epoch = np.full(len(frame), "", dtype=object)
    for name, (a, b) in EPOCHS.items():
        mask = (first >= a) & (first <= b)
        epoch[mask] = name
        valid |= mask & (end < len(date)) & (last <= b)
    guard(
        (epoch != "").all()
        and np.array_equal(labels.epoch, epoch)
        and np.array_equal(labels.end5, np.where(valid, last, "")),
        "标签期限不是信号后第六个交易日或跨越原有分段",
    )
    ix = np.flatnonzero(valid)
    ok = panel.open_active[start[ix], j[ix]] & panel.open_active[end[ix], j[ix]]
    use = ix[ok]
    s, e, col = start[use], end[use], j[use]
    values = np.full(len(frame), np.nan)
    values[use] = panel.o[e, col] / panel.o[s, col]
    # Only intervening corporate actions can affect the opening-price ratio.
    for d in range(1, 6):
        c, p = panel.c[s + d - 1, col], panel.prev[s + d, col]
        values[use] *= np.divide(c, p, out=np.ones(len(use)), where=(c > 0) & (p > 0))
    values -= 1
    code = panel.codes[col]

    def side(days, buy):
        loc = (days, col)
        return _reasons(
            code, date[days], panel.o[loc], panel.prev[loc], panel.st[loc], buy
        )

    entry, exit_ = side(s, True), side(e, False)
    reject = np.full(len(frame), "", dtype=object)
    reject[ix[~ok]] = "no_open"
    reject[use] = np.where(entry != "", entry, exit_)
    guard(
        np.array_equal(labels.reject5, reject)
        and np.allclose(labels.observed5, values, equal_nan=True, atol=1e-15, rtol=0)
        and np.array_equal(
            labels.y5, np.where(reject == "", labels.observed5, np.nan), equal_nan=True
        ),
        "五日回报或开盘方向限制复核不符",
    )
    return float(np.nanmax(abs(labels.observed5.to_numpy() - values), initial=0.0))


class Observation(NamedTuple):
    end: str
    state: str
    ic: tuple[float, ...]


def _state(values, previous):
    gap, change, breadth, drop, vol = (round(float(x), 12) for x in values)
    guard(0 <= breadth <= 1 and 0 <= drop < 1 and vol >= 0, "市场指标越界")
    if drop >= 0.1 or (vol >= 0.3 and change <= -0.05):
        base = "stress"
    elif gap > 0 and change > 0 and breadth >= 0.6:
        base = "rise"
    elif gap < 0 and change < 0 and breadth <= 0.4:
        base = "fall"
    else:
        base = "mixed"
    guard(base == previous, "原始市场分类不符")
    if base in {"mixed", "stress"} and gap < 0 < change and breadth >= 0.4:
        return "repair"
    return base


def _spearman(x, y):
    seen = np.isfinite(y)
    n = int(seen.sum())
    if 5 * n < 4 * len(y):
        return None
    # Re-rank only the stock pairs with both tradeable endpoints.
    r = rankdata(np.column_stack([x[seen], y[seen]]), axis=0, method="average")
    offset = 2 * r - (n + 1)
    dot = offset.T @ offset
    guard((np.diag(dot) > 0).all(), "有效截面内的排序没有变化")
    return tuple(float(dot[i, 4]) / sqrt(dot[i, i] * dot[4, 4]) for i in range(4))


def _learn(ready, kind):
    if len(ready) < 26:
        return (0.25,) * 4
    selected = [w for w in ready if w.state == kind] if kind else []
    values = []
    for ix in range(4):
        mean = fsum(w.ic[ix] for w in ready) / len(ready)
        value = (26 * mean + fsum(w.ic[ix] for w in selected)) / (26 + len(selected))
        values.append(exp(10 * value))
    total = fsum(values)
    return tuple(0.05 + 0.8 * x / total for x in values)


def _rounded(actual, exact):
    # A rounded unit of 1e-12 is much larger than the double precision error.
    # Permit the other last digit solely at rounding boundaries, and only on-grid.
    ordinary = np.round(exact, 12)
    mismatch = actual != ordinary
    if not mismatch.any():
        return 0
    guard(
        np.array_equal(actual[mismatch], np.round(actual[mismatch], 12))
        and (
            np.abs(actual[mismatch] - exact[mismatch])
            <= 5e-13 + 2 * np.finfo(float).eps
        ).all()
        and np.array_equal(rankdata(actual), rankdata(ordinary)),
        "混合排名或十二位小数舍入不符",
    )
    return int(mismatch.sum())


def _advance(ready, waiting, date):
    while waiting and waiting[0].end < date:
        ready.append(waiting.popleft())
    if ready:
        guard(ready[-1].end < date, "训练包含尚未到期的观察")
    return bool(waiting and waiting[0].end == date)


def _replay(raw, targets, scored):
    ready = deque(maxlen=156)
    waiting = deque()
    states = Counter()
    activated = []
    gap = []
    eligible = 0
    ties = 0
    x = raw[list(EXPERTS)].to_numpy()
    original = raw.state.to_numpy()
    market = raw[MARKET].to_numpy()
    y = targets.y5.to_numpy()
    days = targets.end5.to_numpy()
    values = {k: scored[k].to_numpy() for k in ARMS}
    caps = {k: scored[k + "_cap"].to_numpy() for k in ARMS}
    guard(np.array_equal(x, scored[list(EXPERTS)].to_numpy()), "固定四种原分变化")
    for a, b in [
        ("equal", "flat"),
        ("equal", "scale"),
        ("mix", "route"),
        ("conditional", "smart"),
    ]:
        guard(np.array_equal(values[a], values[b]), "只换仓位时分数变化")
    for date, ix in raw.groupby("signal", sort=False).indices.items():
        state = _state(market[ix[0]], original[ix[0]])
        guard(
            (market[ix] == market[ix[0]]).all()
            and (original[ix] == original[ix[0]]).all(),
            "同周行情分类或市场指标不一致",
        )
        if _advance(ready, waiting, date):
            gap.append(date)
        if len(ready) >= 26:
            activated.append(date)
        states[state] += 1
        points, limit = SPECS[state]
        ranks = rankdata(x[ix], axis=0, method="average")
        equal = ranks.sum(axis=1) / (4 * len(ix))
        manual = ranks @ points / (100 * len(ix))
        pooled = ranks @ _learn(ready, None) / len(ix)
        learned = ranks @ _learn(ready, state) / len(ix)
        blends = {
            "equal": equal,
            "flat": equal,
            "scale": equal,
            "mix": manual,
            "route": manual,
            "pool": pooled,
            "conditional": learned,
            "smart": learned,
        }
        for k in ARMS:
            cap = (
                limit
                if k in {"scale", "route", "smart"}
                else (0.8 if k == "flat" else 0.98)
            )
            guard((caps[k][ix] == cap).all(), "每周仓位上限复核不符 " + k + " " + date)
            if k in blends:
                ties += _rounded(values[k][ix], blends[k])
        if ix[-1] >= len(targets):
            guard(ix[0] == len(targets), "观察截面混入训练标签")
            continue
        end = days[ix[0]]
        guard((days[ix] == end).all(), "同一周出现不同标签到期日")
        ic = _spearman(x[ix], y[ix])
        if ic is not None:
            guard(date < end and (not waiting or waiting[-1].end < end), "到期时钟乱序")
            waiting.append(Observation(end, state, ic))
            eligible += 1
    guard(
        eligible == 504 and len(ready) == 156 and not waiting and activated,
        "可训练周范围不符",
    )
    return {
        "states_including_snapshot": dict(states),
        "training_candidates": eligible,
        "same_day_excluded": len(gap),
        "first_active_signal": activated[0],
        "learned_including_snapshot": len(activated),
        "snapshot_train_weeks": len(ready),
        "snapshot_latest_end": ready[-1].end,
        "rounding_boundaries": ties,
        "scores": len(raw) * len(ARMS),
        "caps": len(raw) * len(ARMS),
    }


def audit(raw, targets, scored):
    """Read-only cross-check for all historical decisions and the last observation."""
    from features import Market
    from growth.inputs import market

    _inputs(raw, targets, scored)
    error = {}
    for tag in ("dev", "recent"):
        ix = np.flatnonzero(raw["sample"].eq(tag))
        panel = market().panel if tag == "dev" else Market("all").panel
        error[tag] = _prices(raw.iloc[ix], targets.iloc[ix], panel)
        del panel
    return {
        "labels": len(targets),
        "usable_labels": int(targets.y5.notna().sum()),
        "max_abs_return_error": max(error.values()),
        "history_weeks": 508,
        "snapshot_weeks": 1,
        **_replay(raw, targets, scored),
    }
