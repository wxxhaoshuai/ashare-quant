"""Independent scalar checks of the two leave-one-session-out signals."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from p0.resilience import FACTORS, build


def reference(p, t, j, purchases, margin):
    start = t - 20 if margin else t - 19
    base, trials = [], []

    def mean(keep):
        total, weighted = 0.0, 0.0
        for i in keep:
            total += p.amount[i, j]
            if margin:
                weighted += purchases[p.days[i], p.codes[j]]
            else:
                h, c, low = p.h[i, j], p.c[i, j], p.low[i, j]
                pos = 2 * (c - low) / (h - low) - 1 if h > low else 0.0
                move = np.sign(c - p.prev[i, j])
                weighted += (pos + move) * p.amount[i, j] / 2
        return weighted / total

    for k in range(4):
        block = list(range(start + k * 5, start + k * 5 + 5))
        base.append(mean(block))
        for day in block:
            trials.append((mean([i for i in block if i != day]), p.days[day]))
    score, removed = min(trials)
    return score, min(base), removed


class TestResilience(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(825)
        days = pd.bdate_range("2021-12-03", periods=36).strftime("%Y-%m-%d").tolist()
        codes = np.array(["sh.600000", "sz.000001"])
        shape = (len(days), len(codes))
        self.p = SimpleNamespace(
            days=days,
            codes=codes,
            o=np.full(shape, 100.0),
            h=rng.integers(106, 111, size=shape).astype(float),
            low=rng.integers(90, 96, size=shape).astype(float),
            c=rng.integers(95, 106, size=shape).astype(float),
            prev=rng.integers(95, 106, size=shape).astype(float),
            amount=rng.uniform(500, 4000, size=shape),
            volume=np.full(shape, 100.0),
            active=np.ones(shape, bool),
        )
        self.values = pd.DataFrame(
            {
                "date": np.repeat(days, 2),
                "code": np.tile(codes, len(days)),
                "buy": rng.integers(0, 500, size=shape).reshape(-1).astype(float),
            }
        )
        self.rows = pd.DataFrame(
            [(t, j, days[t], codes[j], "甲") for t in (20, 25, 30) for j in range(2)],
            columns=["t", "j", "signal", "code", "industry"],
        ).sample(frac=1, random_state=10)
        self.row = self.rows[(self.rows.t == 25) & (self.rows.j == 0)]

    def get(self, rows=None, values=None):
        return build(
            self.values if values is None else values,
            self.p,
            self.row if rows is None else rows,
        )

    def test_scalar_recalculation_all_blocks(self):
        self.assertEqual(self.p.days[20], "2021-12-31")
        z, d = self.get(self.rows, self.values.sample(frac=1, random_state=12))
        self.assertIsInstance(z.index, pd.RangeIndex)
        self.assertIsInstance(d.index, pd.RangeIndex)
        self.assertEqual(list(z), ["r_pressure", "r_margin"])
        self.assertEqual(list(FACTORS), list(z))
        self.assertEqual([x[2] for x in FACTORS.values()], [1, 1])
        buy = self.values.set_index(["date", "code"]).buy.to_dict()
        for k, row in enumerate(self.rows.itertuples()):
            for field in ("pressure", "margin"):
                score, raw, removed = reference(
                    self.p, row.t, row.j, buy, field == "margin"
                )
                self.assertAlmostEqual(z.at[k, "r_" + field], score)
                self.assertAlmostEqual(d.at[k, field + "_raw"], raw)
                self.assertEqual(d.at[k, field + "_day"], removed)
                self.assertLessEqual(score, raw)

    def test_flat_prices_zero_buy_and_first_tie(self):
        for x in (self.p.h, self.p.low, self.p.c):
            x[:] = 100
        self.p.prev[:] = 99
        self.values.buy = 0.0
        z, d = self.get()
        np.testing.assert_allclose(z, [[0.5, 0.0]])
        np.testing.assert_allclose(d[["pressure_raw", "margin_raw"]], z)
        self.assertEqual(d.pressure_day[0], self.p.days[6])
        self.assertEqual(d.margin_day[0], self.p.days[5])

    def test_last_trading_day_can_be_the_decisive_one(self):
        self.p.amount[:] = 1000
        self.values.buy = 400.0
        self.values.loc[self.values.date.isin(self.p.days[20:24]), "buy"] = 50
        self.p.prev[:] = 99
        self.p.c[:] = self.p.h
        self.p.c[21:25] = self.p.low[21:25]
        z, d = self.get()
        np.testing.assert_allclose(z, [[-1.0, 0.05]])
        self.assertAlmostEqual(d.pressure_raw[0], -0.6)
        self.assertAlmostEqual(d.margin_raw[0], 0.12)
        self.assertEqual(d.pressure_day[0], self.p.days[25])
        self.assertEqual(d.margin_day[0], self.p.days[24])

    def test_clocks_ignore_later_records(self):
        z, d = self.get()
        self.values.loc[self.values.date >= self.p.days[25], "buy"] = np.nan
        self.values.loc[self.values.date < self.p.days[5], "buy"] = np.nan
        self.p.c[:5] = np.nan
        self.p.c[26:] = np.nan
        self.p.prev[5] = np.nan
        a, b = self.get()
        pd.testing.assert_frame_equal(z, a)
        pd.testing.assert_frame_equal(d, b)
        self.p.c[25] = np.nan
        self.assert_missing("pressure")
        self.assertEqual(z.r_margin[0], self.get()[0].r_margin[0])

    def assert_missing(self, field, values=None):
        z, d = self.get(values=values)
        self.assertTrue(np.isnan(z.at[0, "r_" + field]))
        self.assertTrue(np.isnan(d.at[0, field + "_raw"]))
        self.assertEqual(d.at[0, field + "_day"], "")

    def test_missing_day_must_not_be_dropped(self):
        for i in (5, 24):
            v = self.values.drop(index=2 * i)
            self.assert_missing("margin", v)
            self.assertTrue(self.get(values=v)[0].r_pressure.notna().all())
        for buy in (np.inf, -1, np.nan, self.p.amount[6, 0] + 0.001):
            v = self.values.copy()
            v.at[12, "buy"] = buy
            self.assert_missing("margin", v)
        self.p.active[5] = False
        self.assert_missing("margin")
        self.assertTrue(self.get()[0].r_pressure.notna().all())

    def test_bad_ohlc_amount_halt_and_volume(self):
        for key, bad in (
            ("h", 99),
            ("low", 101),
            ("o", np.nan),
            ("c", np.inf),
            ("amount", 0),
            ("active", False),
            ("prev", 0),
        ):
            with self.subTest(key=key):
                x = getattr(self.p, key)
                old, x[9, 0] = x[9, 0], bad
                self.assert_missing("margin")
                self.assert_missing("pressure")
                x[9, 0] = old
        self.p.volume[6, 0] = 0
        self.assert_missing("pressure")
        self.assertTrue(self.get()[0].r_margin.notna().all())

    def test_no_index_wrap_or_duplicate_keys(self):
        for t in (18, 19):
            rows = self.row.assign(t=t, signal=self.p.days[t])
            z, d = self.get(rows)
            self.assertEqual(z.r_pressure.isna()[0], t < 19)
            self.assertTrue(z.r_margin.isna()[0])
            self.assertEqual(d.margin_day[0], "")
        for rows in (
            self.row.assign(t=26),
            self.row.assign(j=-1),
            self.row.assign(code=self.p.codes[1]),
            pd.concat([self.row, self.row]),
        ):
            with self.assertRaises(ValueError):
                self.get(rows)
        with self.assertRaises(ValueError):
            self.get(values=pd.concat([self.values, self.values.iloc[[12]]]))
        z, d = self.get(pd.DataFrame(columns=self.rows.columns))
        self.assertEqual(z.shape, (0, 2))
        self.assertEqual(d.shape, (0, 4))


if __name__ == "__main__":
    unittest.main()
