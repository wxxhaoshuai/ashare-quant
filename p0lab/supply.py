"""Three signed supply hypotheses. Input is a complete signal-date cohort."""

import numpy as np
import pandas as pd

from alpha.common import guard

_WINDOW = 30
_BASE = (
    "含信号日的30个交易日，须逐日在交易且开高低收、前收、成交额A及股数均有限为正，"
    "开收及成交均价V=100A/股数须在高低价内（价格为分，V容许对数误差1e−8），否则缺失。"
)
FACTORS = {
    "x_intraday_asym": (
        "日内冲击不对称",
        _BASE
        + "令r=ln(收/开)，I=ln(|r|/(A/窗内A中位数))。取r>0日的I中位数减r<0日的I中位数，"
        "平盘不计，任一侧少于5日缺失。等额交易更易推高股价，提示卖盘较薄。",
        1,
    ),
    "x_sector_hold": (
        "行业增量守价",
        _BASE + "按信号日行业固定完整有效股票，行业空缺或组内不足6只则缺失。"
        "日份额S=A/组内当日总额，S超过个股窗内S中位数的1.25倍（对数差须再大于1e−10）为异常日。"
        "按时间等分6段各5日，取出现异常且ln(收/V)>1e−10的段数减出现异常且ln(收/V)<−1e−10的段数，"
        "再除以6。两类同段抵消，无事件为0。反复吸引同行成交并守住均价提示持续承接。",
        1,
    ),
    "x_price_mass": (
        "邻近成交支撑",
        _BASE
        + "仅将前29日成交额分入价带。对日i，D=ln(收ᵢ/Vᵢ)+自次日至信号日的Σln(收/前收)，"
        "即现价相对复权成交均价的对数距离。D/0.02先四舍六入五成双至10位小数，再取最近整数k，"
        "半整数向远离零取整。令Wₖ为该带成交额占前29日总额之比。"
        "对非零价带求Σk×exp(1−|k|)×Wₖ²。邻近下方的密集成交区提供支撑，"
        "上方构成阻力，分散或远离现价时影响减弱。",
        1,
    ),
}


def _asymmetry(o, c, log_a):
    # The stock's log median amount cancels between the two medians.
    r = np.log(c) - np.log(o)
    impact = np.log(np.abs(r), out=np.zeros_like(r), where=r != 0) - log_a
    up, down = r > 0, r < 0
    ok = (up.sum(1) >= 5) & (down.sum(1) >= 5)
    out = np.full(len(o), np.nan)
    if ok.any():

        def middle(mask):
            return np.nanmedian(np.where(mask[ok], impact[ok], np.nan), axis=1)

        out[ok] = middle(up) - middle(down)
    return out


def _sector(industry, log_a, gap):
    out = np.full(len(industry), np.nan)
    group, names = pd.factorize(industry.replace("", pd.NA))
    count = np.bincount(group[group >= 0], minlength=len(names))
    ix = np.flatnonzero((group >= 0) & np.isin(group, np.flatnonzero(count >= 6)))
    if len(ix):
        ids = group[ix]
        total = np.full((len(names), _WINDOW), -np.inf)
        np.logaddexp.at(total, ids, log_a[ix])
        share = log_a[ix] - total[ids]
        # Median of the shares, in log space. The two central days have equal weight.
        ordered = np.partition(share, (14, 15), axis=1)
        median = np.logaddexp(ordered[:, 14], ordered[:, 15]) - np.log(2.0)
        unusual = share - median[:, None] > np.log(1.25) + 1e-10

        def repeat(side):
            return (unusual & side).reshape(-1, 6, 5).any(2).sum(1)

        out[ix] = (repeat(gap[ix] > 1e-10) - repeat(gap[ix] < -1e-10)) / 6
    return out


def _mass(log_c, prev, gap, amount):
    daily = log_c[:, 1:] - np.log(prev[:, 1:])
    after = np.cumsum(daily[:, ::-1], axis=1)[:, ::-1]
    distance = np.round((gap[:, :-1] + after) / 0.02, 10)
    band = np.sign(distance) * np.floor(np.abs(distance) + 0.5)
    # Sum by (row, band) without allocating a dense grid of price levels.
    past = amount[:, :-1]
    weight = past / past.max(axis=1, keepdims=True)
    weight /= weight.sum(axis=1, keepdims=True)
    order = np.argsort(band, axis=1, kind="stable")
    k = np.take_along_axis(band, order, 1)
    start = np.flatnonzero(np.diff(k, axis=1, prepend=np.nan) != 0)
    mass = np.add.reduceat(np.take_along_axis(weight, order, 1).ravel(), start)
    level = k.ravel()[start]
    score = level * np.exp(1 - np.abs(level)) * mass**2
    return np.bincount(start // (_WINDOW - 1), weights=score, minlength=len(k))


def _cohort(p, day, stocks, industry):
    loc = (np.arange(day - _WINDOW + 1, day + 1), stocks[:, None])
    o, h, low, c, prev, a, volume = (
        np.asarray(x[loc], dtype=float)
        for x in (p.o, p.h, p.low, p.c, p.prev, p.amount, p.volume)
    )
    valid = (p.active[loc] == 1) & (low <= np.minimum(o, c)) & (h >= np.maximum(o, c))
    for x in (o, h, low, c, prev, a, volume):
        valid &= np.isfinite(x) & (x > 0)
    ix = np.flatnonzero(valid.all(1))
    out = np.full((len(stocks), len(FACTORS)), np.nan)
    if len(ix):
        log_v = np.log(a[ix]) + np.log(100.0) - np.log(volume[ix])
        inside = (
            (log_v >= np.log(low[ix]) - 1e-8) & (log_v <= np.log(h[ix]) + 1e-8)
        ).all(1)
        ix = ix[inside]
        if len(ix):
            log_a, log_c = np.log(a[ix]), np.log(c[ix])
            gap = log_c - log_v[inside]
            out[ix, 0] = _asymmetry(o[ix], c[ix], log_a)
            out[ix, 1] = _sector(industry.iloc[ix], log_a, gap)
            out[ix, 2] = _mass(log_c, prev[ix], gap, a[ix])
    return out


def build(p, rows):
    """Use only complete cohorts supplied by the caller. Return rows in input order."""
    out = np.full((len(rows), len(FACTORS)), np.nan)
    if len(rows):
        guard(
            all(pd.api.types.is_integer_dtype(rows[k]) for k in ("t", "j")),
            "量价窗口索引非整数",
        )
        t, j = (rows[k].to_numpy(dtype=np.int64, na_value=-1) for k in ("t", "j"))
        guard(
            ((t >= 0) & (t < len(p.days))).all()
            and ((j >= 0) & (j < len(p.codes))).all()
            and np.array_equal(np.asarray(p.days)[t], rows.signal)
            and np.array_equal(np.asarray(p.codes)[j], rows.code)
            and not rows.duplicated(["t", "j"]).any(),
            "量价窗口样本错位或重复",
        )
        industry = rows.industry.astype("string").str.strip()
        for day, idx in rows.groupby("t", sort=False).indices.items():
            if day >= _WINDOW - 1:
                # Deterministic floating-point group sums under row permutations.
                ix = idx[np.argsort(j[idx])]
                out[ix] = _cohort(p, int(day), j[ix], industry.iloc[ix])
    guard(not np.isinf(out).any(), "量价窗口因子无穷值")
    return pd.DataFrame(out, columns=list(FACTORS))
