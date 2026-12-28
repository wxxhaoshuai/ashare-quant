"""Independent synthetic tests of pre-signal financing demand."""

import math
import statistics as stats
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from p0lab.demand import FACTORS, build


def _scalar(values, p, rows, t, j):
    """Reconstruct a single complete stock using date/code keys and Python lists."""
    buys = values.set_index(["date", "code"]).buy.to_dict()
    peers = rows.loc[rows.t == t, "j"].tolist()
    excess, r, d, cash, amount = [], [], [], [], []
    for day in range(t - 20, t):
        b = buys[p.days[day], p.codes[j]]
        cash.append(b)
        amount.append(p.amount[day, j])
        r.append(round(b / float(amount[-1]), 12))
        d.append(round(float(p.c[day, j]) / p.o[day, j] - 1, 12))
        market = stats.median(
            round(buys[p.days[day], p.codes[k]] / float(p.amount[day, k]), 12)
            for k in peers
        )
        excess.append(r[-1] - market)

    def entropy(xs):
        return sum(x / sum(xs) * math.log(sum(xs) / x) for x in xs if x)

    return (
        stats.mean(sorted(excess[10:])[:5]) - stats.median(excess[:10]),
        stats.correlation(r[:-1], d[1:]) - stats.correlation(d[:-1], r[1:]),
        entropy(amount) - entropy(cash),
    )


class TestDemand(unittest.TestCase):
    def setUp(self):
        days = pd.bdate_range("2021-12-01", periods=31).strftime("%Y-%m-%d").tolist()
        codes = np.array(["sh.600000", "sz.000001", "sz.000002", "sh.600003"])
        self.t = days.index("2021-12-31")
        self.start = self.t - 20
        rng = np.random.default_rng(428)
        shape = len(days), len(codes)
        o = rng.integers(90, 110, size=shape).astype(float)
        c = o + rng.integers(-7, 8, size=shape)
        amount = rng.integers(50, 200, size=shape) * 100.0
        self.p = SimpleNamespace(
            days=days,
            codes=codes,
            o=o,
            h=np.maximum(o, c) + 1,
            low=np.minimum(o, c) - 1,
            c=c,
            prev=np.roll(c, 1, axis=0),
            active=np.ones(shape, bool),
            amount=amount,
            volume=amount / o,
        )
        self.v = pd.DataFrame(
            {
                "date": np.repeat(days, len(codes)),
                "code": np.tile(codes, len(days)),
                "buy": rng.integers(0, 4800, size=amount.size).astype(float),
            }
        )
        self.rows = pd.DataFrame(
            {
                "t": self.t,
                "j": range(len(codes)),
                "signal": days[self.t],
                "code": codes,
                "industry": ["甲", "乙", "甲", "乙"],
            },
            index=[9, 4, 0, 12],
        )

    def test_independent_formula_and_unsorted_weeks(self):
        later = self.rows.iloc[1:].assign(t=self.t + 5, signal=self.p.days[self.t + 5])
        rows = pd.concat([later, self.rows]).sample(frac=1, random_state=2)
        z = build(self.v.sample(frac=1, random_state=3), self.p, rows)
        self.assertEqual(list(z), ["y_excess", "y_lead", "y_entropy"])
        self.assertEqual(list(z), list(FACTORS))
        self.assertEqual([item[2] for item in FACTORS.values()], [1, 1, -1])
        self.assertIsInstance(z.index, pd.RangeIndex)
        self.assertTrue(all(dtype.kind == "f" for dtype in z.dtypes))
        expected = [_scalar(self.v, self.p, rows, t, j) for t, j in zip(rows.t, rows.j)]
        np.testing.assert_allclose(z, expected, rtol=0, atol=6e-13)

    def test_price_and_money_scale(self):
        initial = build(self.v, self.p, self.rows)
        scale = np.array([0.25, 2, 25, 100])
        self.p.amount *= scale
        self.v.buy *= np.tile(scale, len(self.p.days))
        for key in ("o", "c", "h", "low", "prev"):
            getattr(self.p, key)[self.t - 7 :] *= scale
        pd.testing.assert_frame_equal(
            initial, build(self.v, self.p, self.rows), check_exact=True
        )

    def test_common_heat_and_constant_ratios(self):
        r = np.array([0.10, 0.20, 0.30, 0.40])
        self.v.buy = (self.p.amount * r).ravel()
        z = build(self.v, self.p, self.rows)
        self.assertTrue(z.y_lead.isna().all())
        np.testing.assert_array_equal(z[["y_excess", "y_entropy"]], 0)
        cash = self.p.amount * r
        cash[self.t - 10 :] += self.p.amount[self.t - 10 :] * 0.05
        cash[self.t - 10 :, 3] += self.p.amount[self.t - 10 :, 3] * 0.04
        self.v.buy = cash.ravel()
        z = build(self.v, self.p, self.rows)
        np.testing.assert_array_equal(z.y_excess, [0, 0, 0, 0.04])
        self.p.c[:] = self.p.o
        self.assertTrue(build(self.v, self.p, self.rows).y_lead.isna().all())

    def test_zero_and_isolated_buy(self):
        self.p.amount[:] = 5000
        v = self.v.assign(buy=0.0)
        v.at[self.start * 4, "buy"] = 5000
        z = build(v, self.p, self.rows)
        self.assertAlmostEqual(z.y_entropy[0], math.log(20), places=11)
        self.assertTrue(z.y_entropy.iloc[1:].isna().all())
        # Day 1 is excluded from the reverse correlation.
        self.assertTrue(z.y_lead.isna().all())
        np.testing.assert_array_equal(z.y_excess, 0)

    def test_reject_bad_or_missing_purchases_and_exclude_from_market(self):
        peers = build(self.v, self.p, self.rows.iloc[1:])
        first = self.start * 4
        bad = [np.nan, np.inf, -0.01, self.p.amount[self.start, 0] + 0.01]
        for value in bad + [None]:
            with self.subTest(value=value):
                v = self.v.copy()
                if value is None:
                    v = v.drop((self.t - 1) * 4)
                else:
                    v.at[first, "buy"] = value
                z = build(v, self.p, self.rows)
                self.assertTrue(z.iloc[0].isna().all())
                pd.testing.assert_frame_equal(z.iloc[1:].reset_index(drop=True), peers)
        v = self.v[self.v.date != self.p.days[self.start + 5]]
        self.assertTrue(build(v, self.p, self.rows).isna().all().all())

    def test_invalid_bars(self):
        for key, value in (
            ("active", False),
            ("o", 0),
            ("low", 200),
            ("h", 50),
            ("c", np.nan),
            ("amount", np.inf),
            ("amount", 0),
            ("prev", 0),
            ("prev", np.nan),
        ):
            with self.subTest(key=key, value=value):
                x = getattr(self.p, key)
                loc = self.t - 1, 1
                old, x[loc] = x[loc], value
                z = build(self.v, self.p, self.rows)
                x[loc] = old
                self.assertTrue(z.iloc[1].isna().all())
                self.assertTrue(z.drop(index=1).notna().all().all())

    def test_history_truncation_and_signal_or_future_perturbation(self):
        initial = build(self.v, self.p, self.rows)
        start, t = self.start, self.t
        outside = np.r_[0:start, t : len(self.p.days)]
        for key in ("o", "h", "low", "c", "prev", "amount", "volume"):
            getattr(self.p, key)[outside] = np.nan
        self.p.prev[start] = np.nan
        self.p.active[outside] = False
        self.v.loc[self.v.date.isin(np.array(self.p.days)[outside]), "buy"] = -1
        pd.testing.assert_frame_equal(initial, build(self.v, self.p, self.rows))
        # Keep t only as a calendar label. Price matrices end at t-1.
        truncated = SimpleNamespace(
            days=self.p.days[start : t + 1],
            codes=self.p.codes,
            **{
                k: v[start:t]
                for k, v in vars(self.p).items()
                if k not in ("days", "codes")
            },
        )
        z = build(self.v.iloc[4 * start : 4 * t], truncated, self.rows.assign(t=20))
        pd.testing.assert_frame_equal(initial, z)

    def test_eligibility_history_and_cohort_size(self):
        self.assertEqual(build(self.v, self.p, self.rows.iloc[:0]).shape, (0, 3))
        earlier = self.rows.assign(t=self.t - 1, signal=self.p.days[self.t - 1])
        self.assertTrue(build(self.v, self.p, earlier).isna().all().all())
        z = build(self.v, self.p, self.rows.iloc[:2])
        self.assertTrue(z.y_excess.isna().all())
        self.assertTrue(z[["y_lead", "y_entropy"]].notna().all().all())
        self.p.days = self.p.days[3:]
        rows = self.rows.assign(t=self.t - 3)
        self.assertTrue(build(self.v, self.p, rows).isna().all().all())

    def test_alignment_and_duplicate_fences(self):
        for rows in (
            self.rows.assign(t=20),
            self.rows.assign(j=-1),
            self.rows.assign(j=0),
            self.rows.assign(j=0.5),
            pd.concat([self.rows, self.rows]),
        ):
            with self.assertRaises(ValueError):
                build(self.v, self.p, rows)
        with self.assertRaises(ValueError):
            build(pd.concat([self.v, self.v.iloc[[4 * self.start]]]), self.p, self.rows)


if __name__ == "__main__":
    unittest.main()
