"""Three financing demand hypotheses using only completed pre-signal sessions."""

import numpy as np
import pandas as pd

from alpha.common import guard
from p0.credit import _purchases
from p0.resilience import _components

_RULE = (
    "自2021-12-31起，仅用信号前20至前1个交易日。20日均须交易，开高低收有效，"
    "成交额为正，第2日起前收为正。任一天不符或融资买入额缺失、为负、超过成交额则整窗留空。"
    "R为融资买入额除以成交额，R、日内收益和最终得分均舍入至小数点后12位。"
)
FACTORS = {
    "y_excess": (
        "持续相对融资升温",
        _RULE + "在该信号完整窗口股票中每日以R减去当日截面R中位数得E，不足3股留空。"
        "后10日最低5个E的均值减前10日E中位数。若相对参与度在较弱的日子也升高，"
        "可能意味着个股融资需求持续增强。",
        1,
    ),
    "y_lead": (
        "融资领先日内走强",
        _RULE + "日内收益D为收盘价除以开盘价减1。窗内19对相邻日，取R与次日D的皮尔逊相关"
        "减去D与次日R的皮尔逊相关，任一序列恒定留空。若融资参与更常先于日内走强，"
        "可能反映尚在延续的买盘，差值用于区分事后追涨。",
        1,
    ),
    "y_entropy": (
        "融资相对成交集中度",
        _RULE
        + "分别以每日成交额、融资买入额占各自20日总额的比重w计算日期熵H=−Σw·ln(w)，"
        "零项计0，融资买入总额为零留空。取成交额熵减融资买入额熵。"
        "融资买入比成交更集中于少数日期时，短期拥挤可能加大回撤风险。",
        -1,
    ),
}


def _corr(x, y):
    # A constant decimal sequence need not be exactly equal to its computed mean.
    varying = (np.ptp(x, axis=1) > 0) & (np.ptp(y, axis=1) > 0)
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return np.divide(
        (x * y).sum(axis=1), den, where=varying, out=np.full(len(x), np.nan)
    )


def _entropy(x):
    total = x.sum(axis=1, keepdims=True)
    w = np.divide(x, total, where=total > 0, out=np.full_like(x, np.nan))
    log_w = np.log(w, where=w > 0, out=np.zeros_like(w))
    return -(w * log_w).sum(axis=1)


def _week(p, slots, j, buy):
    ok, cash, amount = _components(p, slots, j, buy)
    out = np.full((len(j), len(FACTORS)), np.nan)
    if not ok.any():
        return out
    loc = slots[ok], j[ok, None]
    r = np.round(cash / amount, 12)
    d = np.round(np.asarray(p.c[loc], float) / p.o[loc] - 1, 12)
    if len(r) >= 3:
        excess = r - np.median(r, axis=0)
        weak = np.sort(excess[:, 10:], axis=1)[:, :5].mean(axis=1)
        out[ok, 0] = weak - np.median(excess[:, :10], axis=1)
    out[ok, 1] = _corr(r[:, :-1], d[:, 1:]) - _corr(d[:, :-1], r[:, 1:])
    out[ok, 2] = _entropy(amount) - _entropy(cash)
    return np.round(out, 12)


def build(values, p, rows):
    """Use each supplied signal cross section independently, restoring row order."""
    out = pd.DataFrame(np.nan, index=pd.RangeIndex(len(rows)), columns=list(FACTORS))
    if rows.empty:
        return out
    days, codes = np.asarray(p.days), np.asarray(p.codes)
    guard(
        all(pd.api.types.is_integer_dtype(rows[k]) for k in ("t", "j")),
        "融资需求日期或股票索引非整数",
    )
    t, j = (rows[k].to_numpy(dtype=np.int64, na_value=-1) for k in ("t", "j"))
    guard(
        (days[1:] > days[:-1]).all()
        and ((t >= 0) & (t < len(days))).all()
        and ((j >= 0) & (j < len(codes))).all()
        and np.array_equal(days[t], rows.signal)
        and np.array_equal(codes[j], rows.code)
        and not rows.duplicated(["t", "j"]).any(),
        "融资需求日期或股票错位、重复",
    )
    ix = np.flatnonzero((t >= 20) & (days[t] >= "2021-12-31"))
    if not len(ix):
        return out

    weeks = rows.iloc[ix].groupby("t", sort=False).indices
    dates = np.unique(np.array(list(weeks))[:, None] + np.arange(-20, 0))
    stocks, sj = np.unique(j[ix], return_inverse=True)
    purchases = _purchases(values, days[dates], codes[stocks])
    for signal, group in weeks.items():
        take = ix[group]
        window = np.arange(signal - 20, signal)
        slots = np.broadcast_to(window, (len(take), 20))
        buy = purchases[np.searchsorted(dates, window), sj[group, None]]
        out.iloc[take] = _week(p, slots, j[take], buy)
    guard(not np.isinf(out.to_numpy()).any(), "融资需求因子出现无穷值")
    return out
