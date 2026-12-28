"""Only synthetic, in-memory daily panels. No returns beyond any signal are used."""

import unittest
from copy import deepcopy
from itertools import pairwise
from math import ceil, fsum, log
from statistics import median
from types import SimpleNamespace

import numpy as np
import pandas as pd

from p0.tape import FACTORS, build


def flat(n=1, days=40):
    def fill(x):
        return np.full((days, n), float(x))

    return SimpleNamespace(
        days=np.arange(days),
        codes=np.array([f"s{i}" for i in range(n)]),
        o=fill(1000),
        h=fill(1020),
        low=fill(980),
        c=fill(1000),
        prev=fill(1000),
        active=fill(1).astype(bool),
        amount=fill(10000),
        volume=fill(1000),
    )


def sample(p, *times):
    return pd.DataFrame(
        [
            (t, j, p.days[t], code, "行业")
            for t in times
            for j, code in enumerate(p.codes)
        ],
        columns=["t", "j", "signal", "code", "industry"],
    )


def random_panel():
    rng = np.random.default_rng(248)
    p = flat(29, 60)
    shape = p.c.shape
    p.c[:] = np.rint(1000 * np.exp(rng.normal(0, 0.016, shape).cumsum(axis=0)))
    p.prev[1:] = p.c[:-1]
    p.o[:] = p.prev
    p.h[:] = np.maximum(p.o, p.c) + rng.integers(3, 20, shape)
    p.low[:] = np.minimum(p.o, p.c) - rng.integers(3, 20, shape)
    v = p.c + rng.choice([-2, 2], shape)
    p.volume[:] = rng.integers(1, 500, shape) * 100
    p.amount[:] = p.volume * v / 100
    return p


def reference(p, j):
    """Scalar check for a complete 40-day cohort ending at index 39."""

    def daily(k):
        return [log(p.c[i, k] / p.prev[i, k]) for i in range(40)]

    a = p.amount[:40, j].tolist()
    v = [100 * a[i] / p.volume[i, j] for i in range(40)]
    c = p.c[:40, j].tolist()
    r = daily(j)
    x = [money * max(0, change) for money, change in zip(a, r)]
    w = [(p.h[i, j] - p.low[i, j]) / p.prev[i, j] for i in range(40)]
    large = sorted(w)[ceil(0.75 * len(w)) - 1]
    supply, shrink = [], []
    net = 0
    for i in range(1, 40):
        if min(a[i], a[i - 1]) > median(a):
            if c[i] > v[i] and c[i - 1] > v[i - 1]:
                net += 1
            if c[i] < v[i] and c[i - 1] < v[i - 1]:
                net -= 1
        if w[i - 1] > median(w) and w[i - 1] >= large:
            supply.append(log(a[i] / median(a)))
        if max(r[i - 1], r[i]) < 0:
            shrink.append(log(a[i - 1] / a[i]))
    market = [median(cross) for cross in zip(*(daily(k) for k in range(len(p.codes))))]
    norms = [median(p.amount[:40, k]) for k in range(len(p.codes))]
    stress, rally, excess = [], [], []
    for i, m in enumerate(market):
        b = [p.amount[i, k] / norm for k, norm in enumerate(norms)]
        s = log(b[j] / median(b))
        if m < 0:
            stress.append(s)
            excess.append(r[i] - m)
        if m > 0:
            rally.append(s)
    # Independent chain from reinvesting at each daily close.
    wealth = 1
    costs = []
    for i in range(40):
        wealth *= c[i] / p.prev[i, j]
        costs.append(wealth * v[i] / c[i])
    trapped = fsum(a[i] for i in range(39) if costs[i] > wealth * (1 + 1e-10))
    pairs = list(pairwise(r))
    return [
        net / 39,
        fsum(x) ** 2 / (40 * fsum(y * y for y in x)),
        median(supply) if len(supply) >= 3 else np.nan,
        median(shrink) if len(shrink) >= 3 else np.nan,
        median(excess),
        median(stress) - median(rally),
        trapped / fsum(a[:39]),
        -2 * fsum(u * v for u, v in pairs) / fsum(u * u + v * v for u, v in pairs),
    ]


class TapeTest(unittest.TestCase):
    def test_random_scalar_comparison(self):
        p = random_panel()
        got = build(p, sample(p, 39))
        expected = [reference(p, j) for j in range(len(p.codes))]
        self.assertEqual(list(got), list(FACTORS))
        self.assertEqual([x[2] for x in FACTORS.values()], [1] * 6 + [-1, -1])
        np.testing.assert_allclose(got, expected, atol=1e-13, equal_nan=True)

    def test_empty_short_bad_alignment_and_duplicates(self):
        p = flat()
        empty = build(p, sample(p))
        self.assertEqual(empty.shape, (0, 8))
        self.assertTrue(build(p, sample(p, 38)).isna().all().all())
        rows = sample(p, 39)
        for bad in (
            rows.assign(t=-1),
            rows.assign(j=-1),
            rows.assign(code="x"),
            rows.assign(signal=0),
            pd.concat([rows, rows]),
        ):
            with self.assertRaises(ValueError):
                build(p, bad)
        p.h[-1] = 999
        with self.assertRaises(ValueError):
            build(p, rows)

    def test_breaks_no_bridging_or_stale_values(self):
        p = flat(5)
        p.c[:] = 990
        p.active[19, 0] = False
        p.prev[19, 2] = 0
        p.volume[19, 3] = 0
        p.c[19, 4] = np.inf
        # Only the two pairs immediately next to day 19 could differ from flat.
        p.amount[19] = 50000
        p.amount[19, 1] = np.nan
        p.volume[:19] *= 2
        p.amount[:19] *= 2
        got = build(p, sample(p, 39))
        self.assertTrue(got.q_overhang.isna().all())
        np.testing.assert_allclose(got.q_bounce, -1)
        np.testing.assert_allclose(got.q_sell_drain, 0)
        self.assertTrue(p.active[19, 1:].all())
        p.active[:4, 0] = False
        p.active[-1, 1] = False
        p.active[:3, 2] = False
        check = build(p, sample(p, 39))
        self.assertTrue(check.iloc[:2].isna().all().all())
        self.assertEqual(check.q_bounce[2], -1)

    def test_adjacent_pairs_gap_and_zero_range(self):
        p = flat(2)
        p.amount[7:10] = [19900, 20100]
        p.volume[7:10] = 2000
        rows = sample(p, 39)
        np.testing.assert_allclose(build(p, rows).q_bid_pairs, [2 / 39, -2 / 39])
        p.active[8] = False
        np.testing.assert_allclose(build(p, rows).q_bid_pairs, [0, 0])
        p.h[:] = p.low[:] = p.c
        with np.errstate(all="raise"):
            self.assertTrue(build(p, rows).isna().all().all())
            p.active[:] = False
            self.assertTrue(build(p, rows).isna().all().all())

    def test_minimum_event_count_no_future_pair(self):
        p = flat(days=41)
        p.h[[1, 5, 39]] = 1200
        p.amount[[2, 6, 40]] *= 2
        p.c[[1, 2, 5, 6, 39, 40]] = 990
        rows = sample(p, 39)
        cols = ["q_supply", "q_sell_drain"]
        self.assertTrue(build(p, rows)[cols].isna().all().all())
        p.h[10] = 1200
        p.amount[11] *= 2
        p.c[10:12] = 990
        np.testing.assert_allclose(build(p, rows)[cols].iloc[0], [log(2), -log(2)])
        p.active[11] = False
        self.assertTrue(build(p, rows)[cols].isna().all().all())

    def test_single_day_and_repeated_contribution(self):
        p = flat(3)
        p.c[10, 0] += 10
        p.c[:10, 1] += 10
        got = build(p, sample(p, 39))
        np.testing.assert_allclose(got.q_up_breadth[:2], [1 / 40, 10 / 40])
        self.assertTrue(np.isnan(got.q_up_breadth[2]))

    def test_market_coverage_and_direction(self):
        p = flat(21)
        p.c[:5] = 980
        p.c[:5, 0] = 990
        p.c[5:10] = 1010
        p.amount[:5, 0] *= 2
        p.volume[:5, 0] *= 2
        rows = sample(p, 39)
        cols = ["q_down_alpha", "q_stress_share"]
        got = build(p, rows)
        np.testing.assert_allclose(got[cols].iloc[0], [log(990 / 980), log(2)])
        small = build(p, rows.iloc[:19])
        self.assertTrue(small[cols].isna().all().all())
        pd.testing.assert_frame_equal(
            small.drop(columns=cols), got.iloc[:19].drop(columns=cols)
        )
        p.active[0, -2:] = False
        self.assertTrue(build(p, rows)[cols].isna().all().all())
        p.active[0] = True
        p.active[6, -2:] = False
        down_only = build(p, rows)[cols]
        self.assertTrue(down_only.q_down_alpha.notna().all())
        self.assertTrue(down_only.q_stress_share.isna().all())

    def test_market_requires_half_the_eligible_cohort(self):
        p = flat(41)
        p.c[:5] = 990
        p.c[5:10] = 1010
        rows = sample(p, 39)
        p.active[1, 20:] = False
        # 20 of 41 clears the absolute floor, but falls short of half.
        self.assertTrue(build(p, rows).q_down_alpha.isna().all())
        # The ineligible stock is removed from the denominator as well.
        p.active[-1, -1] = False
        result = build(p, rows)
        self.assertEqual(result.q_down_alpha.notna().sum(), 20)
        self.assertEqual(result.q_stress_share.notna().sum(), 20)
        self.assertTrue(result.iloc[-1].isna().all())

    def test_split_adjustment_and_signal_day_cost_exclusion(self):
        p = random_panel()
        rows = sample(p, 39)
        expected = build(p, rows)
        for field in ("o", "h", "low", "c", "prev"):
            getattr(p, field)[20:] /= 2
        p.volume[20:] *= 2
        pd.testing.assert_frame_equal(build(p, rows), expected)
        p = flat()
        p.amount[:9] = 10100
        p.amount[-1] = 10000 * 101
        p.volume[-1] = 100000
        self.assertAlmostEqual(build(p, sample(p, 39)).q_overhang[0], 909 / 3909)

    def test_cohort_order_future_and_window_bound(self):
        p = random_panel()
        base = build(p, sample(p, 39))
        later = build(p, sample(p, 49))
        rows = sample(p, 39, 49).sample(frac=1, random_state=17)
        combined = build(p, rows)
        self.assertIsInstance(combined.index, pd.RangeIndex)
        expected = (
            pd.concat([base, later], ignore_index=True)
            .iloc[rows.index]
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(combined, expected, check_exact=True)
        prefix = deepcopy(p)
        for key, arr in vars(prefix).items():
            if key != "codes":
                setattr(prefix, key, arr[:40])
        pd.testing.assert_frame_equal(
            build(prefix, sample(prefix, 39)), base, check_exact=True
        )
        p.active[:10] = False
        p.amount[:10] = np.nan
        pd.testing.assert_frame_equal(build(p, sample(p, 49)), later, check_exact=True)


if __name__ == "__main__":
    unittest.main()
