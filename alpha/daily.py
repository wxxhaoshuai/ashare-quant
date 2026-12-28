"""Signal-close daily-bar hypotheses. Values are raw, signs are fixed separately."""

import numpy as np
import pandas as pd

from alpha.common import guard

# No sign or formula depends on an observed evaluation-period return.
BASE = {
    "turn_20": ("平均换手", "20日平均换手率，至少18个有效日", -1),
    "turn_ratio": ("换手加速", "近5日均换手率除以近60日均换手率", -1),
    "CORR20": ("价量相关", "20日复权收盘与 log(1+复权成交量) 的相关系数", -1),
    "CORD30": ("涨跌与量变", "30日价格比与 log(1+量比) 的相关系数", -1),
    "close20": ("收盘位置", "20日成交额加权的收盘位置，从日低 −1 到日高 +1", 1),
    "up20": ("涨跌额占比", "20日上涨日减下跌日成交额，再除以总成交额", 1),
    "volume_ratio": ("近期放量", "近5日均成交额除以前15日均成交额", -1),
    "agreement": ("方向一致", "收高且上涨的日数减收低且下跌的日数，再除以有效日数", 1),
}
DAILY = {
    "d_efficiency": ("趋势效率", "日对数收益之和除以其绝对值之和", 1),
    "d_draw_resist": (
        "回撤抵抗",
        "从起点开始累计日收益，取相对历史高点跌幅最大的负值",
        1,
    ),
    "d_down_dry": ("下跌缩量", "1 减下跌日均成交额相对全部有效日均额的比值", 1),
    "d_absorb": ("探低承接", "低于前收时，下影线占前收比率的成交额加权均值", 1),
    "d_fade": (
        "放量冲高回落",
        "成交额超过窗口均额时，上影线占前收比率的成交额加权均值",
        -1,
    ),
    "d_churn": (
        "放量滞涨跌",
        "日成交额超过均额的部分乘以 1 减实体占振幅的比率，再除以总额",
        -1,
    ),
    "d_clv_shift": ("收盘位置改善", "近5日与此前15日的成交额加权收盘位置之差", 1),
    "d_quiet_push": ("低量推进", "成交额低于窗口均额时的平均日对数收益", 1),
    "d_recovery": ("低开修复", "低开日从开盘到收盘的平均对数收益", 1),
    "d_night": ("隔夜溢价", "隔夜平均对数收益减去日内平均对数收益", 1),
    "d_vwap": ("收盘超均价", "收盘相对当日成交均价的溢价，以成交额加权平均", 1),
    "d_impact": ("单位成交冲击", "每日绝对收益除以按亿元计的成交额，再取均值", -1),
    "d_lift": ("日内推升", "按成交额加权的开收盘涨跌方向均值", 1),
    "d_shock": ("放量急涨", "单日正收益与成交额相对均额倍数的乘积最大值", -1),
    "d_persist": ("持续收高", "把20日分成四段，取各段成交额加权收盘位置的最小值", 1),
    "d_follow": (
        "放量后跟随",
        "放量上涨后的下一交易日平均对数收益，两天都必须在窗口内且可观测",
        1,
    ),
    "d_spread": ("日内振幅", "最高与最低价之差占前收的比例，取日均值", -1),
    "d_up_share": ("上涨增量", "上涨日成交额占比减上涨日天数占比", 1),
}
CONTROLS = ["price", "_adv20", "_mom20", "_vol20", "turn_20"]


def registry(items):
    return {
        key: {"name": name, "formula": formula, "direction": direction}
        for key, (name, formula, direction) in items.items()
    }


def ratio(a, b):
    x, y = np.broadcast_arrays(a, b)
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y > 0)


def daily(p, t, j):
    """Each row reads only [t-19,t]. No padded future bars or pooled code IDs."""
    t, j = np.asarray(t), np.asarray(j)
    guard(
        t.shape == j.shape and t.ndim == 1 and (t >= 19).all() and (j >= 0).all(),
        "日线窗口越界",
    )
    loc = (t[:, None] + np.arange(-19, 1), j[:, None])
    o, h, l, c, prev, amount, volume = [
        np.asarray(z[loc], dtype=float)
        for z in (p.o, p.h, p.low, p.c, p.prev, p.amount, p.volume)
    ]
    valid = (
        p.active[loc]
        & np.isfinite(o + h + l + c + prev + amount + volume)
        & (volume > 0)
        & (amount > 0)
        & (prev > 0)
        & (l > 0)
    )
    guard(
        np.all(~valid | ((l <= np.minimum(c, o)) & (h >= np.maximum(c, o)))),
        "日线高低范围冲突",
    )
    count = valid.sum(1)
    whole = valid.reshape(-1, 4, 5).sum(2)
    enough = (count >= 18) & (whole.min(1) >= 4) & valid[:, -1]
    # Neutral arithmetic on inactive dates is only for summation. Means use
    # active denominators and transitions require consecutive valid days.
    o, h, l, c, prev, volume = [
        np.where(valid, x, 1.0) for x in (o, h, l, c, prev, volume)
    ]
    a = np.where(valid, amount, 0.0)
    total = a.sum(1)
    avg = ratio(total, count)[:, None]

    def mean(x, mask=valid):
        take = valid & mask
        return ratio(np.where(take, x, 0).sum(1), take.sum(1))

    def wavg(x, mask=valid):
        w = np.where(valid & mask, a, 0)
        return ratio((np.where(w > 0, x, 0) * w).sum(1), w.sum(1))

    log = np.log(c / prev)
    log_oc = np.log(c / o)
    ret = c / prev - 1
    up = c > prev
    high = a > avg
    clv = np.divide(2 * c - h - l, h - l, out=np.zeros_like(h), where=h > l)
    body = np.divide(np.abs(c - o), h - l, out=np.zeros_like(h), where=h > l)
    lw = (np.minimum(c, o) - l) / prev
    uw = (h - np.maximum(c, o)) / prev
    bands = (a * clv).reshape(-1, 4, 5).sum(2)
    amts = a.reshape(-1, 4, 5).sum(2)
    segments = ratio(bands, amts)
    path = np.cumsum(log, axis=1)
    peak = np.maximum(0, np.maximum.accumulate(path, axis=1))
    following = up[:, :-1] & high[:, :-1] & valid[:, :-1] & valid[:, 1:]
    vwap_gap = ratio(c * volume, 100 * a) - 1
    impact = ratio(1e8 * np.abs(ret), a)
    z = {
        "d_efficiency": ratio(log.sum(1), np.abs(log).sum(1)),
        "d_draw_resist": np.expm1((path - peak).min(1)),
        "d_down_dry": 1 - ratio(mean(a, c < prev), avg[:, 0]),
        "d_absorb": wavg(lw, l < prev),
        "d_fade": wavg(uw, high),
        "d_churn": ratio((np.maximum(a - avg, 0) * (1 - body)).sum(1), total),
        "d_clv_shift": segments[:, -1] - ratio(bands[:, :3].sum(1), amts[:, :3].sum(1)),
        "d_quiet_push": mean(log, a < avg),
        "d_recovery": mean(log_oc, o < prev),
        "d_night": mean(np.log(o / prev) - log_oc),
        "d_vwap": wavg(vwap_gap),
        "d_impact": mean(impact),
        "d_lift": wavg(np.sign(c - o)),
        "d_shock": ratio((np.maximum(ret, 0) * a).max(1), avg[:, 0]),
        "d_persist": segments.min(1),
        "d_follow": ratio((log[:, 1:] * following).sum(1), following.sum(1)),
        "d_spread": mean((h - l) / prev),
        "d_up_share": ratio((up * a).sum(1), total) - mean(up),
        "_mom20": np.expm1(log.sum(1)),
        "_vol20": np.sqrt(
            ratio(np.where(valid, (ret - mean(ret)[:, None]) ** 2, 0).sum(1), count - 1)
        ),
        "_adv20": np.log(np.where(avg[:, 0] > 0, avg[:, 0], np.nan)),
    }
    frame = pd.DataFrame(z).where(enough[:, None].repeat(len(z), axis=1))
    guard(not np.isinf(frame.to_numpy()).any(), "日线因子无穷值")
    frame["_daily_n"] = count
    return frame


def build(p, rows):
    t, j = rows.t.to_numpy(), rows.j.to_numpy()
    guard(
        np.array_equal(p.codes[j], rows.code)
        and np.array_equal(np.asarray(p.days)[t], rows.signal),
        "日线样本错位",
    )
    return pd.concat(
        [daily(p, t[i : i + 4096], j[i : i + 4096]) for i in range(0, len(rows), 4096)],
        ignore_index=True,
    )
