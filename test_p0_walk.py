"""Synthetic cross sections for the P0 walk-forward estimators."""

import json
import unittest

import numpy as np
import pandas as pd

from alpha.daily import CONTROLS
from p0 import credit, tape, walk


def synthetic(sizes):
    dates = pd.date_range("2000-01-07", periods=len(sizes), freq="7D")
    k = np.concatenate([np.arange(n) for n in sizes])
    frame = pd.DataFrame(
        {
            "signal": np.repeat(dates.strftime("%Y-%m-%d"), sizes),
            "code": k,
            "industry": "A",
        }
    )
    frame[[*CONTROLS, *tape.FACTORS, *credit.FACTORS]] = 1.0
    frame["q_bid_pairs"] = (k % 2).astype(float)
    labels = frame[["signal", "code"]].copy()
    labels["end20"] = np.repeat(
        (dates + pd.Timedelta(days=28)).strftime("%Y-%m-%d"), sizes
    )
    labels["y20"] = frame.q_bid_pairs
    return frame, labels


class WalkTest(unittest.TestCase):
    def test_boundary_hand_solution_and_unobserved_signal(self):
        f, y = synthetic([100] * 29)
        y.loc[2800:, "y20"] = np.nan
        y.loc[2800:, "end20"] = ""
        out, fits = walk.build(f, y)
        self.assertIsInstance(out.index, pd.RangeIndex)
        self.assertEqual(list(out), ["w_daily", "w_flow"])
        self.assertTrue(out.iloc[:2800].isna().all().all())
        self.assertEqual(len(fits), 58)
        self.assertEqual(fits.used.sum(), 2)
        for row in fits.tail(2).itertuples():
            self.assertEqual((row.weeks, row.rows), (24, 2400))
            self.assertEqual(row.first_signal, f.signal[0])
            self.assertEqual(row.last_signal, f.signal[2300])
            self.assertEqual(row.last_end, f.signal[2700])
            self.assertLess(row.last_end, row.signal)
            # Two equal groups have centered midranks ±1/4. Only X1 varies.
            slope = (1 / 16) / (1 / 16 + 0.01)
            self.assertAlmostEqual(json.loads(row.coefficients)["q_bid_pairs"], slope)
            np.testing.assert_allclose(
                out[row.factor].iloc[-100:], np.tile([-slope / 4, slope / 4], 50)
            )

    def test_equal_weight_per_week_not_per_stock(self):
        f, y = synthetic([100] * 12 + [200] * 12 + [100] * 5)
        y.loc[1200:3599, "y20"] *= -1
        out, fits = walk.build(f, y)
        self.assertEqual(fits.iloc[-1].rows, 3600)
        np.testing.assert_allclose(out.iloc[-100:], 0, atol=1e-13)

    def test_missing_inputs_industry_and_coverage(self):
        f, y = synthetic([125] * 30 + [100])
        # Exactly 100/125 survive for daily. Two otherwise complete stocks
        # share an industry with no other fully observed peers.
        start = 28 * 125
        f.loc[start : start + 22, "price"] = np.nan
        f.loc[start + 23 : start + 24, "industry"] = "B"
        f.loc[start + 25, "c_trim"] = np.inf
        f.loc[start + 125 : start + 150, "q_supply"] = np.nan
        f.loc[start + 250, "industry"] = ""
        out, fits = walk.build(f, y)
        self.assertEqual(fits.tail(6).eligible.tolist(), [100, 99, 99, 99, 99, 99])
        self.assertTrue(out.w_flow.isna().all())
        np.testing.assert_array_equal(
            np.flatnonzero(out.w_daily.notna()), np.arange(start + 25, start + 125)
        )

    def test_insufficient_train_labels_and_financing(self):
        f, y = synthetic([125] * 29)
        y.loc[:24, "y20"] = np.nan
        y.loc[25, "end20"] = ""
        f.loc[125:150, "c_trim"] = np.nan
        out, fits = walk.build(f, y)
        self.assertEqual(fits.tail(2).weeks.tolist(), [23, 22])
        self.assertTrue(out.isna().all().all())

    def test_staggered_endpoints_update_only_when_mature(self):
        f, y = synthetic([125] + [100] * 29)
        days = f.signal.unique()
        y.loc[100:124, "end20"] = days[28]
        _, fits = walk.build(f, y)
        self.assertEqual(fits.tail(4).rows.tolist(), [2400, 2400, 2525, 2525])
        self.assertEqual(fits.tail(4).weeks.tolist(), [24, 24, 25, 25])
        # One additional late row makes this week ineligible only at t=28.
        y.loc[99, "end20"] = days[28]
        _, fits = walk.build(f, y)
        self.assertEqual(fits.tail(4).weeks.tolist(), [23, 23, 25, 25])

    def test_future_label_feature_and_append_invariance(self):
        f, y = synthetic([100] * 34)
        day = f.signal.unique()[28]
        prior = f.signal <= day
        original, audit = walk.build(f, y)
        prefix, short_audit = walk.build(f[prior], y[prior])
        pd.testing.assert_frame_equal(original[prior], prefix, check_exact=True)
        pd.testing.assert_frame_equal(
            audit[audit.signal <= day], short_audit, check_exact=True
        )
        y.loc[y.end20 >= day, "y20"] *= -1
        y.loc[y.signal >= day, "end20"] = ""
        f.loc[~prior, "q_bid_pairs"] *= -1
        perturbed, records = walk.build(f, y)
        pd.testing.assert_frame_equal(perturbed[prior], prefix, check_exact=True)
        pd.testing.assert_frame_equal(
            records[records.signal <= day], short_audit, check_exact=True
        )
        self.assertFalse(perturbed[~prior].equals(original[~prior]))

    def test_single_label_week_acts_only_after_its_endpoint(self):
        f, y = synthetic([100] * 34)
        before, audit = walk.build(f, y)
        y.loc[2800:2899, "y20"] *= -1
        after, changed = walk.build(f, y)
        # Week 28 ends at week 32. Its label first enters week 33.
        pd.testing.assert_frame_equal(
            before.iloc[:3300], after.iloc[:3300], check_exact=True
        )
        pd.testing.assert_frame_equal(
            audit.iloc[:66], changed.iloc[:66], check_exact=True
        )
        np.testing.assert_allclose(after.iloc[3300:], before.iloc[3300:] * 27 / 29)

    def test_cap_by_signal_after_out_of_order_maturity(self):
        f, y = synthetic([100] * 111)
        dates = f.signal.unique()
        y.loc[:99, "end20"] = dates[109]
        y.loc[:99, "y20"] *= -1
        y.loc[100:199, "y20"] = np.nan
        _, fits = walk.build(f, y)
        for row in fits.tail(2).itertuples():
            self.assertEqual(row.weeks, 104)
            self.assertEqual(row.first_signal, dates[2])
            self.assertEqual(row.last_signal, dates[105])
            self.assertEqual(row.last_end, dates[109])
            self.assertAlmostEqual(
                json.loads(row.coefficients)["q_bid_pairs"], 1 / 1.16
            )

    def test_random_explicit_dummy_projection(self):
        f, y = synthetic([120] * 29)
        rng = np.random.default_rng(109)
        names = [*tape.FACTORS, *credit.FACTORS]
        f["industry"] = np.tile(["A", "B", "C"], len(f) // 3)
        f[[*names, *CONTROLS]] = rng.normal(size=(len(f), len(names) + 5))
        f["turn_20"] = f.price
        y["y20"] = rng.normal(size=len(f))
        # Non-default and unrelated indexes must not realign labels.
        f.index = np.arange(len(f)) + 100
        y.index = np.arange(len(y))[::-1]
        out, _ = walk.build(f, y)
        for k, arm in ((8, "w_daily"), (14, "w_flow")):

            def residual(i, k=k):
                sub = f.iloc[i * 120 : (i + 1) * 120].reset_index(drop=True)
                sub["y20"] = y.y20.iloc[i * 120 : (i + 1) * 120].to_numpy()
                ranks = sub[[*names[:k], "y20", *CONTROLS]].rank(pct=True)
                d = np.column_stack(
                    [ranks[CONTROLS], pd.get_dummies(sub.industry, dtype=float)]
                )
                z = ranks.iloc[:, : k + 1].to_numpy()
                return z - d @ np.linalg.pinv(d) @ z

            stacked = np.vstack([residual(i) for i in range(24)])
            x = stacked[:, :k]
            beta = np.linalg.solve(
                x.T @ x + len(x) * 0.01 * np.eye(k), x.T @ stacked[:, k]
            )
            np.testing.assert_allclose(
                out[arm].iloc[-120:], residual(28)[:, :k] @ beta, atol=1e-12
            )

    def test_reject_bad_alignment_order_duplicates_or_endpoints(self):
        f, y = synthetic([100] * 2)
        for a, b in [
            (f, y.iloc[::-1]),
            (f.iloc[::-1], y.iloc[::-1]),
            (f.assign(code=0), y.assign(code=0)),
            (f.assign(y20=0), y),
            (f, y.assign(end20=y.signal)),
            (f, y.assign(end20="2000-99-99")),
            (f, y.iloc[:-1]),
        ]:
            with self.assertRaises(ValueError):
                walk.build(a, b)
        empty, fits = walk.build(f.iloc[:0], y.iloc[:0])
        self.assertEqual(empty.shape, (0, 2))
        self.assertTrue(fits.empty)


if __name__ == "__main__":
    unittest.main()
