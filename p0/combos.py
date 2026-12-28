"""Predefined interactions. Each is an independent candidate, never a fallback blend."""

from math import lcm

import numpy as np
import pandas as pd

from alpha.blend import midranks, rank_grid
from alpha.common import guard
from alpha.panel import FUTURE

FACTORS = {
    "b_pair": (
        "持续收强与融资共振",
        "量价删日下限和融资删日下限分别取同期百分位，取较低者。偏好两项同时靠前。缺一留空。",
        1,
    ),
    "b_quiet": (
        "收强且融资不过热",
        "量价删日下限的百分位与常态融资参与度反向百分位取较低者。偏好量价稳健、融资热度较低的股票。缺一留空。",
        1,
    ),
    "b_dip": (
        "回落后的承接",
        "弱市相对抗跌、连跌缩量、跌后融资参与变化、跌涨日融资参与差四项同周百分位均值。缺一留空。",
        1,
    ),
    "b_session": (
        "日内与多日印证",
        "剔除最大额后的分时成交方向、量价删日下限、相邻日融资延续的同周百分位取最小值。缺一留空。",
        1,
    ),
}

NEEDED = [
    "r_pressure",
    "r_margin",
    "c_trim",
    "q_down_alpha",
    "q_sell_drain",
    "c_after_drop",
    "c_down_gap",
    "i_trim_flow",
    "c_overlap",
]


def build(x):
    guard(
        x.index.equals(pd.RangeIndex(len(x)))
        and not set(x) & FUTURE
        and not x.duplicated(["signal", "code"]).any(),
        "组合含未来数据或行序错误",
    )
    output = np.full((len(x), len(FACTORS)), np.nan)
    fields = x[NEEDED].to_numpy(dtype=float)
    for ix in x.groupby("signal", sort=False).indices.values():
        m = midranks(fields[ix])
        output[ix, 0] = np.minimum(m[:, 0], m[:, 1])
        # Preserve rational ties. Complementing a rounded probability can
        # shift it by an ulp. Rank the negative field directly instead.
        output[ix, 1] = np.minimum(m[:, 0], midranks(-fields[ix, 2]))
        parts = fields[ix, 3:7]
        numerator, denominator = rank_grid(parts)
        unit = lcm(*denominator.tolist())
        guard(4 * unit < 2**53, "组合排名精度不足")
        total = (numerator * (unit // denominator)).sum(axis=1)
        output[ix, 2] = np.where((numerator > 0).all(1), total / (4 * unit), np.nan)
        output[ix, 3] = m[:, [0, 7, 8]].min(axis=1)
    return pd.DataFrame(output, columns=list(FACTORS))


def pressure(x, detail):
    """One predeclared absolute rule, distinct from a cross-sectional score."""
    guard(len(x) == len(detail) and x.index.equals(detail.index), "删日下限与截面错位")
    reference = x.f_fraction.where(x.c_trim.notna())
    grouped = reference.groupby(x.signal)
    gate = grouped.transform("median").where(
        grouped.transform("count") >= np.ceil(0.8 * grouped.transform("size"))
    )
    a, b = x.r_pressure, x.r_margin
    guard(
        (a.isna() == detail.pressure_raw.isna()).all()
        and (b.isna() == detail.margin_raw.isna()).all(),
        "下限状态缺失",
    )
    guard(
        ((a <= detail.pressure_raw + 1e-12) | a.isna()).all()
        and ((b <= detail.margin_raw + 1e-12) | b.isna()).all(),
        "删日下限高于完整段",
    )
    plain = (detail.pressure_raw > 0) & (detail.margin_raw > gate)
    both = (a > 0) & (b > gate)
    guard((~both | plain).all(), "稳健集合不应扩大")
    paired = gate.notna() & a.notna() & b.notna()
    return pd.DataFrame(
        {
            "margin_cut": gate,
            "eligible_pair": paired,
            "plain_pair": plain.where(paired, False),
            "strict_pair": both.where(paired, False),
        }
    )
