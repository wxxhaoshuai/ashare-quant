"""Descriptive robustness checks for the frozen observation. No returns, orders or changes to scores."""

import numpy as np
import pandas as pd

from alpha import OLD, PLAN, live_panel
from alpha.common import guard, read, sha
from flow.credit import shares
from flow.pressure import daily
from forward.clock_cn import shift, weekly

SOURCE = OLD / "exchange" / "observations.parquet"
STAMP = SOURCE.parent / "complete.json"


def previous(day):
    """Find the last weekly observation with disjoint turnover and pressure dates."""
    bound = shift(day, -20)
    before = shift(bound, -1)
    while not weekly(before):
        before = shift(before, -1)
    return before


def prior(day, codes):
    signal = previous(day)
    guard(
        sha(STAMP) == read(PLAN)["upstream"]["artifacts/flow/exchange/complete.json"]
        and sha(SOURCE) == read(STAMP)["files"][SOURCE.name],
        "上次观察文件或凭证已变",
    )
    rows = pd.read_parquet(
        SOURCE,
        filters=[("signal", "=", signal)],
        columns=[
            "signal",
            "credit_first",
            "credit_last",
            "code",
            "label",
            "financing",
            "buy_share",
        ],
    )
    guard(
        len(rows) > 0
        and rows.code.is_unique
        and rows.signal.eq(signal).all()
        and rows.credit_first.eq(shift(signal, -20)).all()
        and rows.credit_last.eq(shift(signal, -1)).all()
        and signal < shift(day, -20),
        "对照周不完整或交易日重叠",
    )
    return signal, rows.set_index("code").reindex(codes)


def arrays(panel, values, codes, dates):
    """Positions are never shifted. Prices end on T, financing ends on T-1."""
    cols = np.array([panel.j[c] for c in codes], dtype=int)
    series = (panel.h, panel.low, panel.c, panel.prev, panel.amount, panel.active)
    bars = [np.asarray(s)[-20:, cols].T.copy() for s in series]
    idx = pd.MultiIndex.from_product([codes, dates[:-1]], names=["code", "date"])
    amount = panel.amount[-21:-1, cols].T.copy()
    buy = (
        values.set_index(["code", "date"], verify_integrity=True)
        .buy.reindex(idx)
        .to_numpy(dtype=float, na_value=np.nan)
        .reshape(len(codes), 20)
    )
    # Keep the original comparison universe, including in a missing-day deletion.
    valid = (np.isfinite(buy) & np.isfinite(amount) & (amount > 0)).all(axis=1)
    buy[~valid] = np.nan
    return bars, buy, amount


def omit(bars, buy, amount, index=None):
    """Mask this day's contribution, keep each price bar's own reference close."""
    guard(index is None or 0 <= index <= 20, "超出观察日范围")
    active = bars[-1].copy()
    include = np.ones(20, dtype=bool)
    if index is not None:
        if index > 0:
            active[:, index - 1] = False
        if index < 20:
            include[index] = False
    price = daily(*bars[:-1], active).label.to_numpy()
    _, ratio, _, _, funding = shares(buy, amount, include)
    return price, funding, ratio


def status(price, funding):
    """Missing membership or an incomplete source must never count as a negative."""
    x, y = np.asarray(price, dtype=float), np.asarray(funding, dtype=float)
    known = np.isin(x, [-1, 0, 1]) & np.isin(y, [-1, 0, 1])
    return np.where(known, ((x == 1) & (y == 1)).astype(int), -1)


def compare(dates, codes, names, old, before, today, dropped):
    original = status(*today[:2])
    past = status(old.label, old.financing)
    outcomes = np.stack([status(p, f) for p, f, _ in dropped], axis=1)
    guard(
        len(dates) == 21
        and dates == sorted(set(dates))
        and dates[0] > before
        and outcomes.shape == (len(codes), len(dates))
        and len(codes) == len(set(codes))
        and list(old.index) == list(codes),
        "逐日去除或两段股票不匹配",
    )
    kept = (outcomes == 1).sum(axis=1)
    known = (outcomes >= 0).sum(axis=1)
    lookup = {-1: "资料不足", 0: "未同时出现", 1: "同时出现"}
    rows, detail = [], []
    for i, code in enumerate(codes):
        failed = {"量价": [], "融资": []}
        by_date = {}
        for j, (p, f, _) in enumerate(dropped):
            d = dates[j]
            outcome = outcomes[i, j]
            reason = lookup[outcome]
            if not outcome:
                reasons = []
                for k, v in (("量价", p[i]), ("融资", f[i])):
                    if v != 1:
                        failed[k].append(d)
                        reasons.append(k)
                reason = "、".join(reasons) + "未满足"
            by_date[f"去掉{d}"] = reason
        record = {
            "code": code,
            "name": names[i],
            "prior": lookup[past[i]],
            "current": lookup[original[i]],
            "kept": int(kept[i]),
            "known": int(known[i]),
            "price_lost": failed["量价"],
            "funding_lost": failed["融资"],
        }
        if original[i] == 1:
            rows.append(record)
        detail.append(
            {
                "证券": code,
                "名称": names[i],
                "前期信号日": before,
                "前期两项": record["prior"],
                "前期融资买入占比": old.buy_share.iloc[i],
                "本期信号日": dates[-1],
                "本期两项": record["current"],
                "本期融资买入占比": today[2][i],
                "去掉一日后可判断次数": int(known[i]),
                "去掉一日后两项同时出现次数": int(kept[i]),
                **by_date,
            }
        )
    selected = original == 1
    summary = {
        "day": dates[-1],
        "first": dates[0],
        "before": before,
        "prior_first": shift(before, -20),
        "prior_known": int((selected & (past >= 0)).sum()),
        "prior_both": int((selected & (past == 1)).sum()),
        "always": int((selected & (kept == len(dates))).sum()),
        "cases": len(dates),
        "pairs": rows,
        "common_price": sorted(set.intersection(*(set(r["price_lost"]) for r in rows)))
        if rows
        else [],
    }
    return summary, pd.DataFrame(detail)


def review(observation):
    day = live_panel.DAY
    guard(
        observation.signal.eq(day).all() and observation.code.is_unique,
        "观察时间或证券异常",
    )
    view = observation.sort_values("code")
    codes = view.code.tolist()
    before, old = prior(day, codes)
    panel, stocks, values, _ = live_panel.read()
    dates = [shift(day, i) for i in range(-20, 1)]
    guard(
        list(panel.days[-21:]) == dates and sorted(stocks.code) == codes,
        "日线时钟或股票池不匹配",
    )
    data = arrays(panel, values, codes, dates)
    base = omit(*data)
    np.testing.assert_array_equal(base[0], view.pressure)
    np.testing.assert_array_equal(base[1], view.participation)
    np.testing.assert_allclose(
        base[2], view.f_fraction, rtol=1e-13, atol=1e-15, equal_nan=True
    )
    variants = [omit(*data, j) for j in range(len(dates))]
    return compare(dates, codes, view.name.tolist(), old, before, base, variants)
