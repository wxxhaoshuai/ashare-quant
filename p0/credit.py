"""Lagged financing purchases. The exchange totals do not identify the buyers."""

import numpy as np
import pandas as pd

from alpha.common import guard
from alpha.daily import ratio

_RULE = (
    "信号前20至前1个交易日，R为每日融资买入额除以成交额。"
    "20日须均有交易、有效开高低收和正成交额，第2日起须有正前收。"
    "任一日买入缺失、为负、超过成交额或行情不满足条件，整窗留空。"
)
FACTORS = {
    "c_trim": (
        "常态融资参与",
        _RULE + "剔除R最高和最低各2日，取余下16日的等权均值。",
        1,
    ),
    "c_overlap": (
        "相邻日融资延续",
        _RULE
        + "19对相邻日中，取每对较小R之和的2倍除以每对两日R之和的总和，分母为零留空。",
        1,
    ),
    "c_down_gap": (
        "跌涨日融资参与差",
        _RULE
        + "第2至20日按收盘对前收划分，下跌日平均R减上涨日平均R，任一类不足3日留空。",
        1,
    ),
    "c_after_drop": (
        "跌后融资参与变化",
        _RULE + "第2至19日中收盘低于前收时，取次日R减当日R的均值，下跌不足3日留空。",
        1,
    ),
    "c_price_bias": (
        "高价融资偏好",
        _RULE
        + "首日价格置1，第2日起连乘收盘与前收之比。以R加权的价格均值除以等权价格均值减1，R之和为零留空。",
        -1,
    ),
    "c_upper_wick": (
        "融资参与伴随冲高回落",
        _RULE + "逐日计算R乘以最高价与开收盘较高价之差再除以开盘价，取20日均值。",
        -1,
    ),
}


def _purchases(values, dates, codes):
    """Use only the common exchange fields, preserving absent observations."""
    take = values.date.isin(dates) & values.code.isin(codes)
    sub = values.loc[take, ["date", "code", "buy"]]
    guard(not sub.duplicated(["date", "code"]).any(), "同日同股融资买入额重复")
    buy = np.full((len(dates), len(codes)), np.nan)
    i = pd.Index(dates).get_indexer(sub.date)
    j = pd.Index(codes).get_indexer(sub.code)
    buy[i, j] = sub.buy.to_numpy(float, na_value=np.nan)
    return buy


def _mean3(x, mask):
    count = mask.sum(axis=1)
    return np.where(count >= 3, ratio(np.where(mask, x, 0).sum(axis=1), count), np.nan)


def _window(p, days, j, buy):
    loc = (days, j[:, None])
    o, h, low, c, amount = (
        np.asarray(x[loc], float) for x in (p.o, p.h, p.low, p.c, p.amount)
    )
    # The first day's preclose could reference a price outside the window.
    prev = np.asarray(p.prev[days[:, 1:], j[:, None]], float)
    valid = (
        p.active[loc]
        & np.isfinite(o)
        & np.isfinite(h)
        & np.isfinite(low)
        & np.isfinite(c)
        & (low > 0)
        & (low <= np.minimum(o, c))
        & (h >= np.maximum(o, c))
        & np.isfinite(amount)
        & (amount > 0)
        & np.isfinite(buy)
        & (buy >= 0)
        & (buy <= amount)
    )
    ok = valid.all(1) & (np.isfinite(prev) & (prev > 0)).all(1)
    out = np.full((len(days), len(FACTORS)), np.nan)
    if not ok.any():
        return out
    r = buy[ok] / amount[ok]
    left, right = r[:, :-1], r[:, 1:]
    down = c[ok, 1:] < prev[ok]
    up = c[ok, 1:] > prev[ok]
    price = np.ones_like(r)
    price[:, 1:] = np.cumprod(c[ok, 1:] / prev[ok], axis=1)
    weighted = ratio((r * price).sum(1), r.sum(1))
    wick = (h[ok] - np.maximum(o[ok], c[ok])) / o[ok]
    out[ok] = np.column_stack(
        (
            np.sort(r, axis=1)[:, 2:-2].mean(1),
            ratio(2 * np.minimum(left, right).sum(1), (left + right).sum(1)),
            _mean3(right, down) - _mean3(right, up),
            _mean3(np.diff(r, axis=1)[:, 1:], down[:, :-1]),
            weighted / price.mean(1) - 1,
            (r * wick).mean(1),
        )
    )
    return out


def build(values, p, rows):
    """Return raw factors in input row order. Directions live only in FACTORS."""
    out = pd.DataFrame(np.nan, index=pd.RangeIndex(len(rows)), columns=list(FACTORS))
    if rows.empty:
        return out
    days, codes = np.asarray(p.days), np.asarray(p.codes)
    guard(
        all(pd.api.types.is_integer_dtype(rows[k]) for k in ("t", "j")),
        "融资日期或证券索引非整数",
    )
    t, j = (rows[k].to_numpy(dtype=np.int64, na_value=-1) for k in ("t", "j"))
    guard(
        (days[1:] > days[:-1]).all()
        and ((t >= 0) & (t < len(days))).all()
        and ((j >= 0) & (j < len(codes))).all()
        and np.array_equal(days[t], rows.signal)
        and np.array_equal(codes[j], rows.code),
        "融资信号日期或股票错位",
    )
    ix = np.flatnonzero((t >= 20) & (days[t] >= "2021-12-31"))
    if not len(ix):
        return out
    slots = t[ix, None] + np.arange(-20, 0)
    dates, di = np.unique(slots, return_inverse=True)
    stocks, sj = np.unique(j[ix], return_inverse=True)
    buy = _purchases(values, days[dates], codes[stocks])
    di = di.reshape(slots.shape)
    for start in range(0, len(ix), 4096):
        batch = slice(start, start + 4096)
        cash = buy[di[batch], sj[batch, None]]
        out.iloc[ix[batch]] = _window(p, slots[batch], j[ix[batch]], cash)
    guard(not np.isinf(out.to_numpy()).any(), "融资因子出现无穷值")
    return out
