import unittest

import numpy as np
import pandas as pd

from alpha import contribution
from alpha.common import read
from alpha.panel import META
from p0 import PLAN, combos, data, freeze


def sample():
    n = 64
    frame = pd.DataFrame(
        {
            "signal": ["2021-12-31"] * 32 + ["2022-01-07"] * 32,
            "epoch": ["validation"] * n,
            "code": list(map(str, range(n))),
            "price": np.arange(n) % 23,
        }
    )
    for k in META:
        if k not in frame:
            frame[k] = ""
    for i, k in enumerate(data.catalog()):
        frame[k] = (np.arange(n) % 7).astype(float)
        frame.loc[:i, k] = np.nan
    return frame


class Lock(unittest.TestCase):
    def test_ranking_with_sparse_inputs(self):
        a = data.catalog()
        frame = sample()
        cfg = read(PLAN)["mixing"]
        s, arms, u = contribution.portfolios(frame, a, cfg)
        z = freeze.legacy_order(frame, a, s, u, cfg)
        self.assertEqual(z["individual_scores"], 64 * 27)
        self.assertEqual(z["inactive"], 21)
        self.assertEqual(len(arms), 28)
        s.loc[30, "extra01"] += 0.001
        with self.assertRaises(AssertionError):
            freeze.legacy_order(frame, a, s, u, cfg)

    def test_inactive_flag(self):
        a = data.catalog()
        frame = sample()
        cfg = read(PLAN)["mixing"]
        s, _, u = contribution.portfolios(frame, a, cfg)
        u.loc[0, "active"] = not u.loc[0, "active"]
        with self.assertRaises(ValueError):
            freeze.legacy_order(frame, a, s, u, cfg)

    def test_one_week_only(self):
        f = sample()
        full = combos.build(f)
        pd.testing.assert_frame_equal(combos.build(f.iloc[:32]), full.iloc[:32])
        self.assertTrue(full.loc[0].isna().all())
        self.assertAlmostEqual(full.b_pair.iloc[-1], 2.5 / 32)
        self.assertTrue(full.loc[32:].notna().all().all())
        with self.assertRaises(ValueError):
            combos.build(f.assign(y20=0))

    def test_frozen_threshold_and_no_missing_credit(self):
        a = pd.DataFrame(
            {
                "signal": [1] * 5 + [2] * 5,
                "f_fraction": [1, 2, 3, 4, 5] * 2,
                "c_trim": [0] * 8 + [np.nan] * 2,
                "r_pressure": [0.1, 0.2, -0.1, 0.2, 0.2] * 2,
                "r_margin": [0.5, 1.0, 2.0, 3.0, 3.5] * 2,
            }
        )
        t = a.assign(pressure_raw=1.0, margin_raw=5.0)
        flags = combos.pressure(a, t)
        self.assertTrue(flags.margin_cut.iloc[:5].eq(3).all())
        self.assertTrue(flags.margin_cut.iloc[5:].isna().all())
        self.assertEqual(flags.plain_pair.sum(), 5)
        self.assertEqual(flags.strict_pair.sum(), 1)
        self.assertEqual(flags.eligible_pair.sum(), 5)
        with self.assertRaises(ValueError):
            combos.pressure(a, t.assign(pressure_raw=0.0))
