"""Deterministic financing checks using only synthetic exchange and bar data."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from p0.credit import FACTORS, build


class TestCredit(unittest.TestCase):
    def setUp(self):
        days = pd.bdate_range("2021-12-01", periods=28).strftime("%Y-%m-%d").tolist()
        self.t = days.index("2021-12-31")
        self.first = self.t - 20
        codes = np.array(["sh.600000", "sz.000001"])
        n = len(days)
        c = np.tile([[100.0, 100.0], [110.0, 110.0]], (n // 2, 1))
        self.p = SimpleNamespace(
            days=days,
            codes=codes,
            o=np.full_like(c, 100),
            h=c + 5,
            low=np.full_like(c, 99),
            c=c,
            prev=np.roll(c, 1, axis=0),
            amount=np.where(c == 100, 1000.0, 2000.0),
            active=np.ones_like(c, bool),
        )
        self.rows = pd.DataFrame(
            {
                "t": self.t,
                "j": [0, 1],
                "signal": days[self.t],
                "code": codes,
                "industry": "甲",
            },
            index=[96, 52],
        )
        self.v = pd.DataFrame(
            {
                "date": np.repeat(days, 2),
                "code": np.tile(codes, n),
                "buy": np.tile([200.0, 100.0, 200.0, 400.0], n // 2),
                "balance": 2000,
                "repay": np.tile([100.0, np.nan], n),
            }
        )

    def get(self, values=None, rows=None):
        return build(
            self.v if values is None else values,
            self.p,
            self.rows if rows is None else rows,
        )

    def test_hand_calculation_and_mapping(self):
        # Alternating R of .20 and .10 for Shanghai, reversed for Shenzhen.
        # Prices 100 and 110 imply Shanghai weighted mean 310/3 vs ordinary 105.
        z = self.get(self.v.sample(frac=1, random_state=2), self.rows.iloc[::-1])
        self.assertIsInstance(z.index, pd.RangeIndex)
        self.assertEqual(
            list(z),
            [
                "c_trim",
                "c_overlap",
                "c_down_gap",
                "c_after_drop",
                "c_price_bias",
                "c_upper_wick",
            ],
        )
        self.assertEqual(list(z), list(FACTORS))
        self.assertEqual([x[2] for x in FACTORS.values()], [1, 1, 1, 1, -1, -1])
        np.testing.assert_allclose(
            z,
            [
                [0.15, 2 / 3, -0.1, 0.1, 1 / 63, 0.0075],
                [0.15, 2 / 3, 0.1, -0.1, -1 / 63, 0.0075],
            ],
        )

    def test_trim_exactly_two_at_either_end(self):
        days = slice(self.first, self.t)
        ix = np.arange(self.first, self.t) * 2
        self.v.loc[ix, "buy"] = self.p.amount[days, 0] * np.arange(1, 21) / 100
        self.v.loc[ix[[0, 1, -2, -1]], "buy"] = [0, 0, 1000, 2000]
        self.assertAlmostEqual(self.get().c_trim[0], 0.105)

    def test_bad_purchase_and_missing_day(self):
        baseline = self.get()
        for value in (np.nan, np.inf, -1, 1000.01):
            with self.subTest(value=value):
                v = self.v.copy()
                v.at[2 * self.first, "buy"] = value
                z = self.get(v)
                self.assertTrue(z.iloc[0].isna().all())
                pd.testing.assert_series_equal(z.iloc[1], baseline.iloc[1])
        v = self.v.drop(index=2 * (self.t - 1))
        self.assertTrue(self.get(v).iloc[0].isna().all())
        v = self.v[self.v.date != self.p.days[self.first + 2]]
        self.assertTrue(self.get(v).isna().all().all())

    def test_invalid_prices_and_halts(self):
        for key, bad in (
            ("active", False),
            ("amount", 0),
            ("amount", np.inf),
            ("prev", 0),
            ("c", np.nan),
            ("o", 0),
            ("h", 95),
            ("low", -1),
        ):
            with self.subTest(key=key, bad=bad):
                x = getattr(self.p, key)
                loc = (self.t - 1, 0)
                old, x[loc] = x[loc], bad
                z = self.get()
                x[loc] = old
                self.assertTrue(z.iloc[0].isna().all())
                self.assertTrue(z.iloc[1].notna().all())

    def test_actual_zero_and_flat_days(self):
        z = self.get(self.v.assign(buy=0.0))
        self.assertTrue(z[["c_overlap", "c_price_bias"]].isna().all().all())
        self.assertTrue(
            (z.drop(columns=["c_overlap", "c_price_bias"]) == 0).all().all()
        )
        self.p.prev[:] = self.p.c
        z = self.get()
        self.assertTrue(z[["c_down_gap", "c_after_drop"]].isna().all().all())
        np.testing.assert_allclose(z.c_price_bias, 0, atol=1e-15)

    def test_last_drop_has_no_successor(self):
        self.p.prev[:] = self.p.c
        self.p.prev[[4, 6, self.t - 1]] += 1
        self.p.prev[[3, 5, 7]] -= 1
        z = self.get()
        self.assertTrue(z.c_after_drop.isna().all())
        self.assertTrue(z.c_down_gap.notna().all())
        self.p.prev[8] += 1
        np.testing.assert_allclose(self.get().c_after_drop, [-0.1, 0.1])

    def test_ignored_fields_and_price_adjustment(self):
        initial = self.get()
        # Quoted prices and comparable preclose change units after a split.
        for key in ("o", "h", "low", "c", "prev"):
            getattr(self.p, key)[self.first + 9 :] *= 0.5
        pd.testing.assert_frame_equal(
            initial, self.get(self.v.drop(columns=["repay", "balance"]))
        )

    def test_no_earlier_or_future_data(self):
        initial = self.get()
        outside = np.r_[0 : self.first, self.t : len(self.p.days)]
        for key in ("o", "h", "low", "c", "prev", "amount"):
            getattr(self.p, key)[outside] = np.nan
        self.p.prev[self.first] = np.nan
        self.p.active[outside] = False
        self.v.loc[self.v.date.isin(np.array(self.p.days)[outside]), "buy"] = -1
        pd.testing.assert_frame_equal(initial, self.get())
        pd.testing.assert_frame_equal(
            initial, self.get(self.v.iloc[2 * self.first : 2 * self.t])
        )

    def test_multiple_weeks_select_their_own_window(self):
        later = self.rows.assign(t=self.t + 5, signal=self.p.days[self.t + 5])
        rows = pd.concat([later, self.rows])
        v = self.v.copy()
        v.loc[v.date == self.p.days[self.t], "buy"] = np.nan
        z = self.get(v, rows)
        self.assertTrue(z.iloc[:2].isna().all().all())
        pd.testing.assert_frame_equal(z.iloc[2:].reset_index(drop=True), self.get())

    def test_earliest_signal_requires_twenty_days(self):
        earlier = self.rows.assign(t=self.t - 1, signal=self.p.days[self.t - 1])
        self.assertTrue(self.get(rows=earlier).isna().all().all())
        self.assertEqual(self.get(rows=self.rows.iloc[:0]).shape, (0, 6))
        self.p.days = (
            pd.bdate_range("2022-01-01", periods=28).strftime("%Y-%m-%d").tolist()
        )
        self.v.date = np.repeat(self.p.days, 2)
        rows = self.rows.assign(t=19, signal=self.p.days[19])
        self.assertTrue(self.get(rows=rows).isna().all().all())
        rows = self.rows.assign(t=20, signal=self.p.days[20])
        self.assertTrue(self.get(rows=rows).notna().all().all())

    def test_reject_wrong_keys_and_duplicates(self):
        for key, value in (("j", -1), ("j", 0), ("t", self.t + 1), ("t", 100)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.get(rows=self.rows.assign(**{key: value}))
        with self.assertRaises(ValueError):
            self.get(pd.concat([self.v, self.v.iloc[[2 * self.first]]]))


if __name__ == "__main__":
    unittest.main()
