"""A repeated signal is descriptive. Never count overlapping sessions as independent."""

import unittest

import pandas as pd

from flow.continuity import continuity
from test_flow_history import trial


class RepeatedSignals(unittest.TestCase):
    def setUp(self):
        self.z, self.outcome = trial()
        self.z[["label", "financing", "sensitivity"]] = 1
        self.code = self.z.code.iloc[0]
        self.times = self.z.t.unique()
        self.focus = self.z.code.eq(self.code)

    def test_skip_four_weeks_when_the_first_buy_day_would_overlap(self):
        x = self.z
        now = self.times[-1]
        dates = x.set_index("t").signal.to_dict()
        x.loc[self.focus & x.t.eq(now - 25), "label"] = -1
        info = continuity(x).loc[self.code]
        self.assertEqual(info.prior_signal, dates[now - 25])
        self.assertNotEqual(info.prior_signal, dates[now - 20])
        self.assertEqual(info.prior_result, "未满足")
        self.assertEqual(
            (info.run_weeks, info.weeks_known, info.weeks_both), (5, 13, 12)
        )

    def test_excluded_stock_and_unknown_are_not_silently_skipped(self):
        x = self.z
        missing = self.focus & x.t.isin([self.times[-3], self.times[-6]])
        x.loc[self.focus & x.t.eq(self.times[-5]), "sensitivity"] = 2
        a = continuity(x[~missing]).loc[self.code]
        self.assertEqual(a.prior_result, "资料不足")
        self.assertTrue(pd.isna(a.prior_share))
        self.assertEqual((a.run_weeks, a.weeks_known, a.weeks_both), (2, 10, 10))
        x.loc[self.focus & x.t.eq(self.times[-1]), "financing"] = 2
        self.assertTrue(pd.isna(continuity(x).loc[self.code].run_weeks))

    def test_streak_is_capped_and_cannot_use_future_returns_or_prior_portfolio(self):
        a = continuity(self.z)
        b = continuity(self.z.assign(gain=-self.outcome, funded=30, score=101))
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        self.assertTrue(a.run_weeks.eq(13).all())
        with self.assertRaises(ValueError):
            continuity(pd.concat([self.z, self.z.iloc[0:1]]))
        with self.assertRaises(ValueError):
            continuity(self.z[self.z.t >= self.times[-3]])
