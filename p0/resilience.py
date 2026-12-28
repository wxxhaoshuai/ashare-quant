"""Worst five-day block after removing any one of its constituent sessions."""

import numpy as np
import pandas as pd

from alpha.common import guard
from p0.credit import _purchases

FACTORS = {
    "r_pressure": (
        "删日后最弱收盘强度",
        (
            "截至信号日20个交易日，按时间分四段各5日。日分数为"
            "0.5×[(2×收盘−最高−最低)/(最高−最低)+sign(收盘−前收)]，零振幅时首项取0。"
            "每段轮流删去1日，以剩余4日成交额加权平均日分数，取20种结果中的最小值。"
            "任一天停牌、开高低收或前收无效、成交量或成交额缺失或非正则留空。"
        ),
        1,
    ),
    "r_margin": (
        "删日后最弱融资参与",
        (
            "信号前20至前1个交易日，按时间分四段各5日。每段轮流删去1日，"
            "取剩余4日融资买入总额除以成交总额，再取20种结果中的最小值。"
            "20日须均有交易、有效开高低收及正成交额，第2日起须有正前收。"
            "任一日停牌、行情不符、融资买入缺失、为负或超过成交额则留空。"
        ),
        1,
    ),
}

# Explicit four-day sums avoid cancellation if the removed session dominates.
_KEEP = np.array([[k for k in range(5) if k != drop] for drop in range(5)])


def _weakest(numerator, amount):
    """Compute both minima and the earliest omitted offset giving the minimum."""
    num = numerator.reshape(-1, 4, 5)
    den = amount.reshape(-1, 4, 5)
    raw = (num.sum(2) / den.sum(2)).min(1)
    scores = (num[:, :, _KEEP].sum(3) / den[:, :, _KEEP].sum(3)).reshape(-1, 20)
    drop = scores.argmin(axis=1)
    return scores[np.arange(len(drop)), drop], raw, drop


def _components(p, slots, j, buy):
    """Validate the full original window, before considering any omissions."""
    loc = (slots, j[:, None])
    o, h, low, c, amount = (
        np.asarray(x[loc], float) for x in (p.o, p.h, p.low, p.c, p.amount)
    )
    valid = p.active[loc] & (low <= np.minimum(o, c)) & (h >= np.maximum(o, c))
    for x in (o, h, low, c, amount):
        valid &= np.isfinite(x) & (x > 0)
    if buy is not None:
        # Match credit.build. The first purchase does not require t-21 prices.
        prev = p.prev[slots[:, 1:], j[:, None]]
        valid[:, 1:] &= np.isfinite(prev) & (prev > 0)
        valid &= np.isfinite(buy) & (buy >= 0) & (buy <= amount)
        ok = valid.all(1)
        return ok, buy[ok], amount[ok]

    prev, volume = p.prev[loc], p.volume[loc]
    valid &= np.isfinite(prev) & (prev > 0) & np.isfinite(volume) & (volume > 0)
    ok = valid.all(1)
    h, low, c, amount = h[ok], low[ok], c[ok], amount[ok]
    pos = np.divide(2 * c - h - low, h - low, out=np.zeros_like(c), where=h > low)
    score = 0.5 * (pos + np.sign(c - prev[ok]))
    return ok, score * amount, amount


def build(values, p, rows):
    """Preserve input order and keep the two clocks and missingness independent."""
    n = len(rows)
    factors = np.full((n, 2), np.nan)
    raw = np.full((n, 2), np.nan)
    omitted = np.full((n, 2), "", dtype=object)
    days, codes = np.asarray(p.days), np.asarray(p.codes)
    guard(
        not n or all(pd.api.types.is_integer_dtype(rows[k]) for k in ("t", "j")),
        "删日检验日期或股票索引非整数",
    )
    t, j = (rows[k].to_numpy(dtype=np.int64, na_value=-1) for k in ("t", "j"))
    guard(
        not n
        or (
            (days[1:] > days[:-1]).all()
            and ((t >= 0) & (t < len(days))).all()
            and ((j >= 0) & (j < len(codes))).all()
            and np.array_equal(days[t], rows.signal)
            and np.array_equal(codes[j], rows.code)
            and not rows.duplicated(["t", "j"]).any()
        ),
        "删日检验的日期或股票错位、重复",
    )
    for lag in (0, 1):
        ix = np.flatnonzero(t >= 19 + lag)
        if lag:
            ix = ix[days[t[ix]] >= "2021-12-31"]
        if not len(ix):
            continue
        slots = t[ix, None] + np.arange(-19, 1) - lag
        if lag:
            dates, di = np.unique(slots, return_inverse=True)
            stocks, sj = np.unique(j[ix], return_inverse=True)
            purchases = _purchases(values, days[dates], codes[stocks])
            di = di.reshape(slots.shape)
        for start in range(0, len(ix), 4096):
            batch = slice(start, start + 4096)
            take, window = ix[batch], slots[batch]
            buy = purchases[di[batch], sj[batch, None]] if lag else None
            ok, num, amount = _components(p, window, j[take], buy)
            if not ok.any():
                continue
            dest = take[ok]
            factors[dest, lag], raw[dest, lag], drop = _weakest(num, amount)
            omitted[dest, lag] = days[window[ok, drop]]
    guard(not (np.isinf(factors).any() or np.isinf(raw).any()), "删日统计出现无穷值")
    detail = pd.DataFrame(
        {
            "pressure_raw": raw[:, 0],
            "margin_raw": raw[:, 1],
            "pressure_day": omitted[:, 0],
            "margin_day": omitted[:, 1],
        }
    )
    return pd.DataFrame(factors, columns=list(FACTORS)), detail
