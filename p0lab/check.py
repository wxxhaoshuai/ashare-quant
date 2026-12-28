"""Separate reconstruction using pandas grouped ranks and explicit four-date lookups."""

import numpy as np
import pandas as pd

from alpha.common import guard
from p0lab import BASE, DATES, KEYS, SLOW, panel


def _ranks(x, days):
    groups = x.groupby(days)
    top = groups.rank(method="average") * 2 - 1
    den = groups.transform("count").clip(lower=1) * 2
    return top, den


def independently(f, valid, usage):
    """Check inputs, neutral fallbacks and rankings for each epoch including observation."""
    k = list(panel.registry())
    slow = ["s_" + x for x in k]
    signs = np.array([v["direction"] for v in panel.registry().values()])
    day = f.signal
    size = day.groupby(day).transform("size")
    oriented = f[k] * signs
    top, den = _ranks(pd.concat([f[BASE], oriented], axis=1), day)
    enabled = den[k].ge(2 * np.ceil(size * 0.8), axis=0) & top[k].notna()
    top[k] = top[k].where(enabled)
    ix = pd.MultiIndex.from_frame(f[KEYS])
    dates = pd.Index(day.drop_duplicates())
    cursor = dates.get_indexer(day)
    stamps = pd.to_datetime(dates)
    elapsed = (stamps[cursor] - stamps[np.maximum(cursor - 3, 0)]).days
    good = (cursor >= 3) & (elapsed <= 35)
    positions = [
        ix.get_indexer(
            pd.MultiIndex.from_arrays([dates[np.maximum(cursor - offset, 0)], f.code])
        )
        for offset in range(4)
    ]
    complete = good & np.all(np.array(positions) >= 0, axis=0)
    numer = top.fillna(0).to_numpy(np.int64)
    denom = den.to_numpy(np.int64)
    # 4 factors of at most 600. Exact product and sum in int64, no running floats.
    guard(denom.max() <= 600 and ix.is_unique, "截面过大或重复")
    n = np.stack([numer[pos] for pos in positions])
    d = np.stack([denom[pos] for pos in positions])
    product = d.prod(axis=0)
    shifted = (n * (product // d)).sum(axis=0) / (4 * product)
    shifted[(n == 0).any(axis=0) | ~complete[:, None]] = np.nan
    np.testing.assert_array_equal(f.price_ready, complete)
    np.testing.assert_array_equal(f[slow].to_numpy(), shifted[:, 1:])
    np.testing.assert_array_equal(
        f[SLOW], np.where(complete, shifted[:, 0], numer[:, 0] / denom[:, 0])
    )
    for fields, values, ref in [(k, oriented, BASE), (slow, f[slow], SLOW)]:
        a, b = _ranks(values, day)
        use = b.ge(2 * np.ceil(size * 0.8), axis=0) & a.notna()
        np.testing.assert_array_equal(valid[fields], use)
        t, u = _ranks(f[ref], day)
        expected = (b.mul(4 * t, axis=0) + a.mul(u, axis=0)).div(b.mul(5 * u, axis=0))
        actual = f[["mix_" + v for v in fields]].to_numpy()
        np.testing.assert_array_equal(
            actual, np.where(use, expected, (t / u).to_numpy()[:, None])
        )
        counts = usage[usage.factor.isin(fields)].pivot(
            index="signal", columns="factor", values="used"
        )
        np.testing.assert_array_equal(counts[fields], use.groupby(day).sum())
    test = usage.drop_duplicates("signal").set_index("signal").loc[dates]
    expected_days = [dates[max(0, i - 3) : i + 1] for i in range(len(dates))]
    np.testing.assert_array_equal(test.window, ["|".join(x) for x in expected_days])
    np.testing.assert_array_equal(test.warm, good[~day.duplicated()])
    return len(f) * (len(k) + len(slow))


def confirm(data):
    frame, coverage, valid, scores, watch = (
        data[k] for k in ("features", "coverage", "flags", "scores", "members")
    )
    guard(
        frame[KEYS].equals(valid[KEYS])
        and not coverage.duplicated(["signal", "factor"]).any()
        and coverage.active.eq(coverage.used > 0).all(),
        "核验输入不完整",
    )
    tested = 0
    for use in (frame.epoch.eq(DATES[0]), frame.epoch.ne(DATES[0])):
        tested += independently(
            frame.loc[use].reset_index(drop=True),
            valid.loc[use].reset_index(drop=True),
            coverage[coverage.signal.isin(frame.loc[use, "signal"])],
        )
    historical = frame.loc[frame.epoch.isin(DATES)].reset_index(drop=True)
    live = frame.loc[frame.epoch.eq("watch")].reset_index(drop=True)
    guard(historical[KEYS].equals(scores[KEYS]), "评分和标识错位")
    cases = {}
    for k in panel.names():
        value = k if k in (BASE, SLOW) else "mix_" + k
        np.testing.assert_array_equal(historical[value], scores[k])
        block = watch[watch.arm.eq(k)].reset_index(drop=True)
        guard(
            block[KEYS].equals(live[KEYS]) and block.member.sum() == 20,
            "观察名单不完整",
        )
        np.testing.assert_array_equal(block.score, live[value])
        ranks = block.sort_values(
            ["score", "code"], ascending=[False, True]
        ).index.to_numpy()
        np.testing.assert_array_equal(
            block["rank"].to_numpy()[ranks], np.arange(1, 301)
        )
        base = SLOW if k.startswith("s_") else BASE
        original = watch[watch.arm.eq(base)].reset_index(drop=True)
        changed = int((block["rank"] != original["rank"]).sum())
        same = int((block.member & original.member).sum())
        guard(
            block.used.any() or (not changed and same == 20), "未启用的观察组仍改变对照"
        )
        cases[k] = {
            "used": int(block.used.sum()),
            "changed": changed,
            "overlap": same,
            "matched": base,
            "selected": int(block.member.sum()),
            "selected_using": int((block.used & block.member).sum()),
        }
    guard(len(watch) == 4200 and tested == 75571 * 12, "观察行数或混合评分数有误")
    return {"mixed_values": tested, "stocks": len(frame), "watch": cases}
