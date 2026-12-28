"""P0 matched experiment. Prices, sector and financing only. No outcome files."""

from collections import deque
from datetime import date
from math import ceil, lcm

import numpy as np
import pandas as pd

from alpha import blend, extra_watch, funding, live_panel, panel, safeguard
from alpha.common import guard, read
from alpha.daily import CONTROLS
from p0 import WATCH, data, freeze
from p0lab import BASE, DATES, KEYS, SLOW, demand, supply

META = list(dict.fromkeys([*panel.META, "epoch", *CONTROLS]))
SLOTS = ["t", "j", "signal", "code", "industry"]


def registry():
    return {
        k: {"name": v[0], "formula": v[1], "direction": v[2], "family": tag}
        for module, tag in ((supply, "volume"), (demand, "financing"))
        for k, v in module.FACTORS.items()
    }


def catalog():
    base = registry()
    return {
        **base,
        **{
            "s_" + k: {
                "name": v["name"] + " · 四期",
                "direction": 1,
                "family": v["family"],
                "formula": "把 "
                + k
                + " 各期有向中位秩百分位按最近4个已记录信号等权平均。四期都要启用且均有值，前后不超过35个自然日。",
            }
            for k, v in base.items()
        },
    }


def names():
    return {
        BASE: "原价量",
        SLOW: "四期价量",
        **{k: spec["name"] for k, spec in catalog().items()},
    }


def inputs(rows, p, raw):
    block = rows[SLOTS].reset_index(drop=True)
    guard(
        len(block)
        and block.signal.is_monotonic_increasing
        and not block.duplicated(KEYS).any(),
        "截面顺序或唯一性错误",
    )
    credit_valid = rows.c_trim.reset_index(drop=True).notna()
    comparable = credit_valid & credit_valid.groupby(block.signal).transform("sum").ge(
        3
    )
    price = supply.build(p, block)
    credit = demand.build(raw[["date", "code", "buy"]], p, block)
    guard(
        price.index.equals(block.index)
        and credit.index.equals(block.index)
        and credit.y_excess.notna().equals(comparable),
        "日线、融资窗口或可用时钟与原档案不同",
    )
    all_cols = pd.concat([price, credit], axis=1).round(12)
    guard(
        list(all_cols) == list(registry()) and not np.isinf(all_cols.to_numpy()).any(),
        "新增因子列或数值异常",
    )
    return pd.concat([rows[META].reset_index(drop=True), all_cols], axis=1)


def raw_frames(deep=False):
    from features import Market
    from growth.inputs import market

    frozen = pd.read_parquet(
        freeze.INPUTS / "features.parquet", columns=META + ["c_trim"]
    )
    live = pd.read_parquet(
        WATCH / "stocks.parquet",
        columns=META + ["c_trim", "rank_price", "member_price", "name"],
    )
    panel_data, visible, raw, proof = live_panel.read()
    guard(
        visible[panel.META].equals(live[panel.META])
        and proof["credit"]["last"] < safeguard.SIGNAL,
        "观察资料日期或标识变化",
    )
    last = inputs(live, panel_data, raw)
    last["epoch"] = "watch"
    del panel_data, visible, raw
    values, _ = funding.load_history(deep=deep)
    values = values[["date", "code", "buy"]]
    segments = []
    for label in ("validation", "recent"):
        mask = frozen.epoch.eq(label)
        if label == "recent":
            mask |= frozen.epoch.eq("snapshot")
        chosen = frozen.loc[mask].reset_index(drop=True)
        m = market() if label == "validation" else Market("all")
        block = inputs(chosen, data._view(m.panel), values)
        if label == "recent":
            block = pd.concat([block, last], ignore_index=True)
        segments.append(block)
        del m
    frame = pd.concat(segments, ignore_index=True)
    guard(
        len(frame) == 74973 + 298 + 300
        and frame.signal.is_monotonic_increasing
        and not frame.duplicated(KEYS).any()
        and frame[KEYS]
        .iloc[:-300]
        .reset_index(drop=True)
        .equals(frozen.loc[frozen.epoch.ne("train"), KEYS].reset_index(drop=True)),
        "历史与观察范围错位",
    )
    return segments, live


def _mean_grid(sequence, stocks, current):
    """Common integer denominator. Preserve true ties even across pool-size changes."""
    columns = current.shape[1]
    n = len(stocks)
    good = np.ones((n, columns), bool)
    grids = []
    for index, top, bottom in sequence:
        loc = index.get_indexer(stocks)
        # Invalid indices are masked before any missing rank is used.
        values = np.zeros((n, columns), np.int64)
        valid = loc >= 0
        values[valid] = top[loc[valid]]
        good &= values > 0
        grids.append((values, bottom))
    result = np.full((n, columns), np.nan)
    for j in range(columns):
        den = lcm(*(int(bot[j]) for _, bot in grids))
        scale = den * len(sequence)
        guard(0 < scale < 2**53, "排名格点超出精确整数范围")
        numer = sum(top[:, j] * (den // int(bot[j])) for top, bot in grids)
        ok = good[:, j]
        result[ok, j] = numer[ok] / scale
    return result


def _rank_z(values, names, ref, mix):
    good = np.isfinite(values)
    active = good.sum(0) >= ceil(len(ref) * mix["minimum_coverage"])
    use = active & good
    z = blend.individual(ref, values, use, mix["extra"])
    keep = blend.midranks(ref)
    guard(
        np.isfinite(z).all()
        and np.array_equal(z[~use], np.broadcast_to(keep[:, None], z.shape)[~use]),
        "缺失或未启用的股票没有回到对应基线",
    )
    return pd.DataFrame(z, columns=names), use, active


def score(frame, cfg):
    """Called once per epoch. The four signals include the current one."""
    raw = registry()
    items = list(raw)
    slow = ["s_" + k for k in items]
    factors = items + slow
    days = cfg["window_signals"]
    guard(
        list(frame) == META + items
        and frame.index.equals(pd.RangeIndex(len(frame)))
        and frame.columns.is_unique
        and not set(frame) & panel.FUTURE
        and not frame.duplicated(KEYS).any()
        and frame.signal.is_monotonic_increasing
        and np.isfinite(frame.price).all()
        and len(set(frame.epoch) & set(DATES)) <= 1
        and days == 4
        and cfg["max_span_days"] == 35
        and cfg["mix"] == {"extra": 0.2, "minimum_coverage": 0.8},
        "截面、特征字段、分段或参数异常",
    )
    queue = deque(maxlen=days)
    calendar = deque(maxlen=days)
    pieces = []
    info = []
    flags = []
    for day, week in frame.groupby("signal", sort=False):
        week = week.reset_index(drop=True)
        stocks = pd.Index(week.code)
        price = week.price.to_numpy(float)
        vals = week[items].to_numpy(float) * [raw[k]["direction"] for k in items]
        direct, use1, on1 = _rank_z(vals, items, price, cfg["mix"])
        top, bottom = blend.rank_grid(np.column_stack([price, vals]))
        top[:, 1:] = np.where(use1, top[:, 1:], 0)
        queue.append((stocks, top, bottom))
        calendar.append(day)
        span = (date.fromisoformat(day) - date.fromisoformat(calendar[0])).days
        warm = len(queue) == days and span <= cfg["max_span_days"]
        means = _mean_grid(queue, stocks, top) if warm else np.full(top.shape, np.nan)
        counted = np.isfinite(means[:, 0])
        avg = np.where(counted, means[:, 0], top[:, 0] / bottom[0])
        part = means[:, 1:]
        smoothed, use2, on2 = _rank_z(part, slow, avg, cfg["mix"])
        base = week.assign(avg4=avg, price_ready=counted)
        for i, k in enumerate(slow):
            base[k] = part[:, i]
        scores = pd.concat([direct, smoothed], axis=1)
        scores.columns = ["mix_" + x for x in factors]
        pieces.append(pd.concat([base, scores], axis=1))
        used = np.column_stack([use1, use2])
        flags.append(pd.DataFrame(used, columns=factors))
        for k, active, take in zip(factors, [*on1, *on2], used.sum(0), strict=True):
            info.append(
                {
                    "signal": day,
                    "epoch": week.epoch.iat[0],
                    "factor": k,
                    "rows": len(week),
                    "smoothed_price": int(counted.sum()),
                    "active": bool(active),
                    "used": int(take),
                    "span_days": span,
                    "window": "|".join(calendar),
                    "warm": warm,
                }
            )
    result = pd.concat(pieces, ignore_index=True)
    guard(result[KEYS].equals(frame[KEYS]), "评分键错误")
    return result, pd.concat(flags, ignore_index=True), pd.DataFrame(info)


def watchlist(live, flags, prior, policy):
    cat = names()
    guard(
        live.signal.eq(safeguard.SIGNAL).all()
        and live.execute.eq(safeguard.SESSION).all()
        and len(live) == live.code.nunique() == 300
        and live[KEYS].equals(prior[KEYS])
        and not set(live) & panel.FUTURE,
        "首日观察越界",
    )
    records = []
    for k in cat:
        values = live[k if k in (BASE, SLOW) else "mix_" + k]
        selected, rank = extra_watch.choose_for(live, values, policy)
        guard(
            selected.sum() == 20 and sorted(rank.tolist()) == list(range(1, 301)),
            "观察名单不完整",
        )
        if k == BASE:
            np.testing.assert_array_equal(selected, prior.member_price)
            np.testing.assert_array_equal(rank, prior.rank_price)
        used = (
            flags[k]
            if k in flags
            else live.price_ready
            if k == SLOW
            else np.ones(len(live), bool)
        )
        records.append(
            live[KEYS].assign(
                name=prior["name"],
                industry=live.industry,
                arm=k,
                score=values,
                used=used,
                rank=rank,
                member=selected,
            )
        )
    return pd.concat(records, ignore_index=True)


def build(cfg, deep=False):
    parts, live = raw_frames(deep)
    results = [score(f, cfg) for f in parts]
    frame, applied, coverage = [
        pd.concat(z, ignore_index=True) for z in zip(*results, strict=True)
    ]
    watch = frame.epoch.eq("watch")
    original = frame.loc[watch].reset_index(drop=True)
    c = coverage[coverage.epoch == "watch"].window.unique().tolist()
    guard(c == ["2026-11-27|2026-12-04|2026-12-11|2026-12-25"], "末四期截面变化")
    observing = watchlist(
        original,
        applied[watch].reset_index(drop=True),
        live,
        read(live_panel.SIGNAL)["plan"]["policy"],
    )
    keys = list(catalog())
    use = frame.epoch.isin(DATES)
    signal = frame.loc[
        use, panel.META + [SLOW] + ["mix_" + k for k in keys]
    ].reset_index(drop=True)
    signal.columns = panel.META + [SLOW] + keys
    guard(
        not set(panel.FUTURE) & set(frame)
        and len(signal) == 74973
        and len(observing) == 4200
        and len(coverage[coverage.epoch.isin(DATES)]) == 252 * len(keys),
        "评分规模或字段不符",
    )
    return {
        "features": frame,
        "flags": pd.concat([frame[KEYS], applied], axis=1),
        "coverage": coverage,
        "scores": signal,
        "members": observing,
    }
