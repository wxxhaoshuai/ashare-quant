"""Weekly ridge forecasts. A label can enter only after its own endpoint."""

import json
from bisect import bisect_right
from collections import defaultdict
from datetime import date
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from alpha.common import guard
from alpha.daily import CONTROLS
from p0 import credit, tape

_RULE = (
    "训练、预测分别在每周完整特征及五项控制齐备且同行至少3家的样本上计算，"
    "须至少100只并覆盖全池80%。训练另须20日标签有效且端点严格早于预测日。"
    "各周各列先取(平均秩−0.5)/样本数，再行业内去均值，剔除价格、20日成交额、"
    "动量、波动及换手五项控制的线性影响，训练目标也同样处理。"
    "最近104个合格历史周等权，最少24周，周内均方损失加0.01倍系数平方和。"
    "当周特征残差乘拟合系数，未达门槛或特征不全留空。"
)
FACTORS = {
    "w_daily": ("滚动日线量价", "使用8项日线量价。" + _RULE, 1),
    "w_flow": ("滚动量价与融资", "使用8项日线量价和6项融资行为。" + _RULE, 1),
}
_INPUTS = {
    "w_daily": list(tape.FACTORS),
    "w_flow": [*tape.FACTORS, *credit.FACTORS],
}
_DETAIL = [
    "signal",
    "factor",
    "first_signal",
    "last_signal",
    "last_end",
    "weeks",
    "rows",
    "used",
    "pool",
    "eligible",
    "coefficients",
]


class _Moments(NamedTuple):
    n: int
    last_end: str
    gram: np.ndarray
    rhs: np.ndarray


def _select(group, eligible, industry):
    """First remove incomplete observations, then enforce the peer minimum."""
    idx = group[eligible[group]]
    _, inv, sizes = np.unique(industry[idx], return_inverse=True, return_counts=True)
    return idx[sizes[inv] >= 3]


def _enough(n, total):
    return n >= 100 and 5 * n >= 4 * total


def _residual(data, industry):
    """FWL on midranks. The first five columns are the controls."""
    ranks = (rankdata(data, axis=0, method="average") - 0.5) / len(data)
    _, inv, sizes = np.unique(industry, return_inverse=True, return_counts=True)
    totals = np.zeros((len(sizes), data.shape[1]))
    np.add.at(totals, inv, ranks)
    ranks -= (totals / sizes[:, None])[inv]
    d, x = ranks[:, : len(CONTROLS)], ranks[:, len(CONTROLS) :]
    z = x - d @ np.linalg.lstsq(d, x, rcond=1e-10)[0]
    z[:, np.linalg.norm(z, axis=0) < 1e-9] = 0.0
    return z


def _training(group, mature, complete, industry, raw, ends, outcomes):
    idx = _select(mature, complete, industry)
    if not _enough(len(idx), len(group)):
        return None
    z = _residual(np.column_stack((raw[idx], outcomes[idx])), industry[idx])
    x, y = z[:, :-1], z[:, -1]
    n = len(idx)
    return _Moments(n, max(ends[idx]), x.T @ x / n, x.T @ y / n)


def _forecast(history, signal, factor, current, pool, raw, industry, out):
    dates = sorted(history)[-104:]
    samples = [history[day] for day in dates]
    used = len(samples) >= 24 and _enough(len(current), pool)
    coefficients = {}
    if used:
        gram = np.mean([m.gram for m in samples], axis=0)
        rhs = np.mean([m.rhs for m in samples], axis=0)
        beta = np.linalg.solve(gram + 0.01 * np.eye(len(rhs)), rhs)
        out[current] = _residual(raw[current], industry[current]) @ beta
        coefficients = dict(zip(_INPUTS[factor], beta.tolist(), strict=True))
    return {
        "signal": signal,
        "factor": factor,
        "first_signal": dates[0] if dates else "",
        "last_signal": dates[-1] if dates else "",
        "last_end": max((m.last_end for m in samples), default=""),
        "weeks": len(dates),
        "rows": sum(m.n for m in samples),
        "used": used,
        "pool": pool,
        "eligible": len(current),
        "coefficients": json.dumps(coefficients, allow_nan=False),
    }


def _validate(frame, labels):
    keys = ["signal", "code"]
    guard(
        not {"y20", "end20"}.intersection(frame.columns)
        and not frame[keys].isna().any().any()
        and not labels[keys].isna().any().any()
        and not frame.duplicated(keys).any()
        and frame.signal.is_monotonic_increasing
        and np.array_equal(frame[keys].to_numpy(), labels[keys].to_numpy()),
        "滚动训练样本错位、乱序、重复或混入标签",
    )
    ends = labels.end20.astype("string").fillna("").to_numpy()
    for s in set(frame.signal.unique()).union(pd.unique(ends)):
        guard(
            isinstance(s, str) and (not s or date.fromisoformat(s).isoformat() == s),
            "滚动训练日期须为ISO日期",
        )
    guard(
        (frame.signal != "").all()
        and ((ends == "") | (ends > frame.signal.to_numpy())).all(),
        "滚动训练端点必须晚于所属信号",
    )
    return ends


def build(frame, labels):
    """Return same-order forecasts and one audit row per week and model.

    A historical week is recomputed if more of its outcomes mature. Each
    snapshot replaces its predecessor, so that the week still has one vote.
    """
    ends = _validate(frame, labels)
    groups = frame.groupby("signal", sort=False, observed=True).indices
    dates = list(groups)
    industry = frame.industry.astype("string").fillna("").str.strip().to_numpy()
    raw = frame[[*CONTROLS, *_INPUTS["w_flow"]]].to_numpy(float, na_value=np.nan)
    matrices = {k: raw[:, : len(CONTROLS) + len(names)] for k, names in _INPUTS.items()}
    complete = {
        k: (industry != "") & np.isfinite(x).all(axis=1) for k, x in matrices.items()
    }
    out = np.full((len(frame), len(FACTORS)), np.nan)
    outcomes = np.full(len(frame), np.nan)
    history = {key: {} for key in FACTORS}
    due = defaultdict(set)
    details = []
    for i, signal in enumerate(dates):
        for past in sorted(due.pop(i, ())):
            group = groups[past]
            mature = group[(ends[group] != "") & (ends[group] < signal)]
            outcomes[mature] = labels.y20.iloc[mature].to_numpy(float, na_value=np.nan)
            mature = mature[np.isfinite(outcomes[mature])]
            for key, x in matrices.items():
                m = _training(group, mature, complete[key], industry, x, ends, outcomes)
                if m is not None:
                    history[key][past] = m
        group = groups[signal]
        for col, key in enumerate(FACTORS):
            current = _select(group, complete[key], industry)
            details.append(
                _forecast(
                    history[key],
                    signal,
                    key,
                    current,
                    len(group),
                    matrices[key],
                    industry,
                    out[:, col],
                )
            )
        # Current endpoints have no role in current stock selection or scoring.
        # Use the first signal strictly AFTER each endpoint, never that day.
        for end in pd.unique(ends[group]):
            if end:
                due[bisect_right(dates, end)].add(signal)
    guard(not np.isinf(out).any(), "滚动预测无穷值")
    return pd.DataFrame(out, columns=list(FACTORS)), pd.DataFrame(
        details, columns=_DETAIL
    )
