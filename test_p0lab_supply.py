"""Synthetic, independent checks for the predeclared supply hypotheses."""

import math
import unittest
from collections import defaultdict
from copy import deepcopy
from statistics import median
from types import SimpleNamespace

import numpy as np
import pandas as pd

from p0lab import supply


def panel(n=40, m=13):
    rng = np.random.default_rng(117)
    c = 1200 + rng.integers(-40, 41, (n, m)).astype(float)
    o = c + rng.integers(2, 21, c.shape) * np.where(np.arange(n)[:, None] % 2, 1, -1)
    volume = rng.integers(20, 100, c.shape) * 100.0
    return SimpleNamespace(
        codes=np.arange(m).astype(str),
        days=np.arange(n).astype(str),
        o=o,
        c=c,
        low=c - 25,
        h=c + 25,
        prev=np.vstack([c[:1], c[:-1]]),
        volume=volume,
        amount=(c + rng.integers(-10, 11, c.shape)) * volume / 100.0,
        active=np.ones(c.shape, dtype=bool),
    )


def cohort(p, day):
    return pd.DataFrame(
        {
            "j": np.arange(len(p.codes)),
            "code": p.codes,
            "t": day,
            "signal": p.days[day],
            "industry": ["甲" if j < 7 else "乙" for j in range(len(p.codes))],
        }
    )


def scalar(p, day, j, members):
    dates = range(day - 29, day + 1)
    a = [p.amount[i, j] for i in dates]
    base = median(a)
    up, down = [], []
    shares, vwaps = [], []
    for i in dates:
        r = math.log(p.c[i, j] / p.o[i, j])
        if r:
            (up if r > 0 else down).append(math.log(abs(r) * base / p.amount[i, j]))
        shares.append(p.amount[i, j] / sum(p.amount[i, k] for k in members))
        vwaps.append(100 * p.amount[i, j] / p.volume[i, j])
    above, below = set(), set()
    for k, i in enumerate(dates):
        if shares[k] > 1.25 * median(shares) * math.exp(1e-10):
            gap = math.log(p.c[i, j] / vwaps[k])
            if abs(gap) > 1e-10:
                (above if gap > 0 else below).add(k // 5)
    profile = defaultdict(float)
    for k, i in enumerate(dates[:-1]):
        value = vwaps[k]
        for h in range(i + 1, day + 1):
            value *= p.prev[h, j] / p.c[h - 1, j]
        z = round(math.log(p.c[day, j] / value) / 0.02, 10)
        band = int(z + math.copysign(0.5, z))
        profile[band] += a[k] / sum(a[:-1])
    mass = sum(k * math.exp(1 - abs(k)) * w**2 for k, w in profile.items())
    return median(up) - median(down), (len(above) - len(below)) / 6, mass


class SupplyTests(unittest.TestCase):
    def test_reference_and_order(self):
        p = panel()
        rows = pd.concat([cohort(p, d) for d in (29, 36)]).sample(
            frac=1, random_state=55
        )
        got = supply.build(p, rows)
        self.assertEqual(list(got), list(supply.FACTORS))
        self.assertEqual(got.shape, (26, 3))
        self.assertTrue(got.index.equals(pd.RangeIndex(len(rows))))
        self.assertTrue((got.dtypes == float).all())
        expected = []
        for r in rows.itertuples():
            members = rows.loc[(rows.t == r.t) & (rows.industry == r.industry), "j"]
            expected.append(scalar(p, r.t, r.j, members))
        np.testing.assert_allclose(got, expected, atol=1e-12)
        self.assertTrue(got.x_sector_hold.abs().sum() > 0)
        reversed_rows = supply.build(p, rows.iloc[::-1])
        np.testing.assert_array_equal(got, reversed_rows.iloc[::-1])

    def test_temporal_isolation(self):
        p = panel()
        rows = cohort(p, 34)
        got = supply.build(p, rows)
        short = deepcopy(p)
        for name, field in vars(p).items():
            if name != "codes":
                setattr(short, name, field[:35].copy())
            if field.ndim == 2:
                field[:5] = 0
                field[35:] = 0
        pd.testing.assert_frame_equal(got, supply.build(short, rows))
        pd.testing.assert_frame_equal(got, supply.build(p, rows))
        self.assertTrue(supply.build(p, cohort(p, 28)).isna().all().all())
        self.assertEqual(supply.build(p, rows[:0]).shape, (0, 3))

    def test_split_and_overnight(self):
        p = panel()
        rows = cohort(p, 29)
        ref = supply.build(p, rows)
        for key in ("o", "c", "h", "low", "prev"):
            getattr(p, key)[12:] /= 2
        p.volume[12:] *= 2
        split = supply.build(p, rows)
        np.testing.assert_allclose(ref, split, atol=1e-12)
        p.prev[20] *= 1.03
        alt = supply.build(p, rows)
        np.testing.assert_array_equal(split.iloc[:, :2], alt.iloc[:, :2])
        self.assertFalse(np.allclose(ref.x_price_mass, alt.x_price_mass))
        # A per-stock change in all amounts leaves relative impact unchanged.
        p.volume[:, 0] *= 10000
        p.amount[:, 0] *= 10000
        np.testing.assert_allclose(
            alt.x_intraday_asym, supply.build(p, rows).x_intraday_asym, atol=1e-12
        )

    def test_coverage(self):
        p = panel()
        rows = cohort(p, 29)
        ref = supply.build(p, rows)
        for name, bad in (
            ("active", False),
            ("o", np.inf),
            ("prev", np.nan),
            ("amount", 0),
            ("volume", -1),
            ("h", 1),
            ("amount", 1e300),
        ):
            with self.subTest(name=name):
                alt = deepcopy(p)
                getattr(alt, name)[17, 7] = bad
                got = supply.build(alt, rows)
                self.assertTrue(got.iloc[7].isna().all())
                self.assertTrue(got.iloc[8:].x_sector_hold.isna().all())
                pd.testing.assert_frame_equal(ref.iloc[:7], got.iloc[:7])
                self.assertTrue(got.iloc[8:, [0, 2]].notna().all().all())
        rows.loc[0, "industry"] = None
        rows.loc[1, "industry"] = "  "
        got = supply.build(p, rows)
        self.assertTrue(got.iloc[:7].x_sector_hold.isna().all())
        self.assertTrue(got.iloc[7:].x_sector_hold.notna().all())
        rows.industry = None
        self.assertTrue(supply.build(p, rows).x_sector_hold.isna().all())

    def test_anomaly_ties_and_blocks(self):
        p = panel(m=7)
        rows = cohort(p, 29)
        p.amount[:] = 10.5
        p.amount[:, 0] = 7
        p.amount[0, 0] = 9  # 1/8 vs 1/10, exactly at the threshold
        p.amount[[5, 6, 10, 11, 15, 20], 0] = 12
        vwap = p.c.copy()
        vwap[[0, 5, 6, 10, 20], 0] -= 1
        vwap[[11, 15], 0] += 1
        p.volume = 100 * p.amount / vwap
        self.assertEqual(supply.build(p, rows).x_sector_hold.iloc[0], 1 / 6)
        p.o[:] = p.c
        p.o[:5] -= 10
        p.o[26:30] += 5
        self.assertTrue(supply.build(p, rows).x_intraday_asym.isna().all())
        p.o[25] += 5
        self.assertTrue((supply.build(p, rows).x_intraday_asym.iloc[1:] > 0).all())

    def test_price_mass_concentration_and_sign(self):
        p = panel()
        rows = cohort(p, 29)
        p.c[:], p.prev[:], p.o[:] = 1000, 1000, 1000
        p.h[:], p.low[:] = 1100, 900
        p.amount[:] = 10000
        for d, expected in [
            (0, 0),
            (0.01, 1),
            (-0.01, -1),
            (0.02, 1),
            (0.04, 2 / math.e),
        ]:
            p.volume[:] = 1000 * math.exp(d)
            np.testing.assert_allclose(
                supply.build(p, rows).x_price_mass, expected, atol=1e-14
            )
        p.volume[:14] = 1000 * math.exp(0.02)
        # All 29 VWAPs are still below the close, with turnover in two bands.
        score = (14 / 29) ** 2 + 2 / math.e * (15 / 29) ** 2
        np.testing.assert_allclose(supply.build(p, rows).x_price_mass, score)
        p.volume[29] *= 0.99
        p.amount[29] *= 0.99
        np.testing.assert_allclose(supply.build(p, rows).x_price_mass, score)

    def test_invalid_rows(self):
        p = panel()
        rows = cohort(p, 29)
        for bad in (
            rows.assign(j=-1),
            rows.assign(t=80),
            rows.assign(code="?"),
            rows.assign(signal="?"),
            rows.assign(t=29.2),
            pd.concat([rows, rows]),
        ):
            with self.assertRaises(ValueError):
                supply.build(p, bad)


if __name__ == "__main__":
    unittest.main()
