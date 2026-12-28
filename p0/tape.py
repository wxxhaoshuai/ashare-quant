"""Daily proxies for demand persistence and liquidity supply, fixed ex ante.

The market is the signal-date cohort provided by the caller. Each cohort
must be complete. No outside securities or observations after its close enter.
"""

import numpy as np
import pandas as pd

from alpha.common import guard

_WINDOW = 40
_BASE = (
    "截至信号日40个交易日，须满窗、信号日有效且至少36个有效日。"
    "有效日须在交易，开高低收、前收、成交额A及股数均有限且为正，"
    "日均价V=成交额/股数（与股价统一为元），r=ln(收盘/前收)。"
    "中位数及求和仅用有效日，相邻日不得跨缺口。"
)
_MARKET = (
    "在本信号周满足上述条件的股票中，逐日取r的中位数M，"
    "当日至少20只有效且覆盖该组一半，否则跳过。"
)
FACTORS = {
    "q_bid_pairs": (
        "连续放量收强",
        _BASE
        + "两日均有振幅的相邻对中，两日成交额均高于各自股票窗内中位数且均收于V之上的对数，"
        "减同样放量但均收于V之下的对数，除以两日均有振幅的全部对数。无可比对时缺失。",
        1,
    ),
    "q_up_breadth": (
        "上涨贡献分散度",
        _BASE + "令x=A×max(r,0)，取(Σx)²/(有效日数×Σx²)。无上涨日时缺失。",
        1,
    ),
    "q_supply": (
        "振幅放大后流动性",
        _BASE + "日振幅=(最高−最低)/前收。振幅高于中位数且不低于第75百分位"
        "（升序第⌈0.75×有效日数⌉位）时，取ln(次日A/窗内A中位数)的中位数。"
        "须次日有效且在窗内，不足3对缺失。",
        1,
    ),
    "q_sell_drain": (
        "连跌缩量",
        _BASE + "相邻两日r均为负时，取ln(首日A/次日A)的中位数。不足3对缺失。",
        1,
    ),
    "q_down_alpha": (
        "弱市相对抗跌",
        _BASE + _MARKET + "取M<0时个股r−M的中位数。个股可比日不足5日缺失。",
        1,
    ),
    "q_stress_share": (
        "弱市相对成交活跃度",
        _BASE + _MARKET + "令B=A/个股窗内A中位数，S=ln(B/当日同组B中位数)。"
        "取M<0时S中位数减M>0时S中位数。任一侧个股可比日不足5日缺失。",
        1,
    ),
    "q_overhang": (
        "历史成交套牢占比",
        _BASE + "前39日逐日计算D=ln(V/当日收盘)−次日至信号日的r之和。"
        "取D>1e−10的成交额占前39日总额比重。须40日均有效，否则缺失。",
        -1,
    ),
    "q_bounce": (
        "相邻涨跌反转",
        _BASE + "对全部有效相邻日对(a,b)，取−2Σ(rₐrᵦ)/Σ(rₐ²+rᵦ²)。分母为零缺失。",
        -1,
    ),
}


def _ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def _median(values, mask, minimum=1):
    """Avoid all-NaN warnings when an event does not occur."""
    take = mask.sum(axis=1) >= minimum
    out = np.full(len(values), np.nan)
    if take.any():
        out[take] = np.nanmedian(np.where(mask[take], values[take], np.nan), axis=1)
    return out


def _cohort(p, t, j):
    loc = (np.arange(t - _WINDOW + 1, t + 1), j[:, None])
    o, h, low, c, prev, amount, volume = (
        np.asarray(x[loc], dtype=float)
        for x in (p.o, p.h, p.low, p.c, p.prev, p.amount, p.volume)
    )
    valid = np.asarray(p.active[loc], dtype=bool)
    for x in (o, h, low, c, prev, amount, volume):
        valid &= np.isfinite(x) & (x > 0)
    guard(
        np.all(~valid | ((low <= np.minimum(c, o)) & (h >= np.maximum(c, o)))),
        "日线高低范围冲突",
    )
    count = valid.sum(axis=1)
    enough = valid[:, -1] & (count >= 36)
    pair = valid[:, :-1] & valid[:, 1:]
    # Neutral arithmetic only. Every aggregate below uses a validity mask,
    # zero weight or the stricter complete-path condition.
    h, low, c, prev, a, volume = (
        np.where(valid, x, 1.0) for x in (h, low, c, prev, amount, volume)
    )
    r = np.log(c / prev)
    vwap = 100 * a / volume  # panel prices in fen
    typical = _median(a, valid)[:, None]
    relative = a / typical
    z = {}

    comparable = pair & (h[:, :-1] > low[:, :-1]) & (h[:, 1:] > low[:, 1:])
    heavy = a > typical
    above, below = heavy & (c > vwap), heavy & (c < vwap)

    def pairs(flag):
        return (comparable & flag[:, :-1] & flag[:, 1:]).sum(axis=1)

    z["q_bid_pairs"] = _ratio(pairs(above) - pairs(below), comparable.sum(axis=1))
    x = a * np.maximum(r, 0)
    z["q_up_breadth"] = _ratio(x.sum(axis=1) ** 2, count * (x**2).sum(axis=1))

    spread = (h - low) / prev
    ordered = np.sort(np.where(valid, spread, np.inf), axis=1)
    q75 = ordered[np.arange(len(j)), np.maximum((3 * count + 3) // 4 - 1, 0)]
    shock = (spread >= q75[:, None]) & (spread > _median(spread, valid)[:, None])
    z["q_supply"] = _median(np.log(relative[:, 1:]), pair & shock[:, :-1], 3)
    first, second = r[:, :-1], r[:, 1:]
    z["q_sell_drain"] = _median(
        np.log(a[:, :-1] / a[:, 1:]), pair & (first < 0) & (second < 0), 3
    )

    market = valid & enough[:, None]
    minimum = max(20, (int(enough.sum()) + 1) // 2)
    m = _median(r.T, market.T, minimum)
    stressed, rising = market & (m < 0), market & (m > 0)
    z["q_down_alpha"] = _median(r - m, stressed, 5)
    s = np.log(relative / _median(relative.T, market.T, minimum))
    z["q_stress_share"] = _median(s, stressed, 5) - _median(s, rising, 5)

    # Compare V_i / C_i to C_t / C_i in chain-linked units. Exclude the
    # signal day's own turnover and refuse to bridge a broken price path.
    after = np.cumsum(r[:, :0:-1], axis=1)[:, ::-1]
    trapped = np.log(vwap[:, :-1] / c[:, :-1]) - after > 1e-10
    past = a[:, :-1]
    z["q_overhang"] = np.where(
        count == _WINDOW, (trapped * past).sum(axis=1) / past.sum(axis=1), np.nan
    )
    z["q_bounce"] = _ratio(
        -2 * (pair * first * second).sum(axis=1),
        (pair * (first**2 + second**2)).sum(axis=1),
    )
    out = np.column_stack([z[key] for key in FACTORS])
    out[~enough] = np.nan
    return out


def build(p, rows):
    """Process one full signal cohort at a time and preserve input row order."""
    out = np.full((len(rows), len(FACTORS)), np.nan)
    if len(rows):
        t, j = rows.t.to_numpy(), rows.j.to_numpy()
        guard(
            t.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and ((t >= 0) & (t < len(p.days))).all()
            and ((j >= 0) & (j < len(p.codes))).all()
            and np.array_equal(np.asarray(p.codes)[j], rows.code)
            and np.array_equal(np.asarray(p.days)[t], rows.signal)
            and not rows.duplicated(["t", "j"]).any(),
            "量价样本错位或重复",
        )
        for day, idx in rows.groupby("t", sort=False).indices.items():
            if day >= _WINDOW - 1:
                out[idx] = _cohort(p, int(day), j[idx])
    guard(not np.isinf(out).any(), "量价因子无穷值")
    return pd.DataFrame(out, columns=list(FACTORS))
