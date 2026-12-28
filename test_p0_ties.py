"""Equal mathematical scores remain tied regardless of arithmetic order."""

from fractions import Fraction
from unittest import TestCase

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from p0.combos import NEEDED, build


class CombinationTies(TestCase):
    def test_preserve_all_four_rational_comparisons(self):
        rng = np.random.default_rng(621)
        for n in (17, 298, 300):
            f = pd.DataFrame({k: rng.permutation(n).astype(float) for k in NEEDED})
            if n == 298:
                for cut, k in enumerate(NEEDED[3:7]):
                    f.loc[:cut, k] = np.nan
            f["signal"] = "2025-01-03"
            f["code"] = [str(i) for i in range(n)]
            vals = build(f)
            ranks = {}
            for key in NEEDED:
                ub = f[key].notna().sum()
                names = rankdata(f[key], nan_policy="omit")
                ranks[key] = [
                    Fraction(int(2 * i - 1), int(2 * ub)) if np.isfinite(i) else None
                    for i in names
                ]
            for i, (a, b, c, d, e, g, h, j, k) in enumerate(
                zip(*ranks.values(), strict=True)
            ):
                r = vals.iloc[i]
                self.assertEqual(r.b_pair, float(min(a, b)))
                self.assertEqual(r.b_quiet, float(min(a, 1 - c)))
                self.assertEqual(r.b_session, float(min(a, j, k)))
                if None not in (d, e, g, h):
                    self.assertEqual(r.b_dip, float((d + e + g + h) / 4))
                else:
                    self.assertTrue(np.isnan(r.b_dip))

    def test_reversal_ties_under_price_rescaling(self):
        from p0.minutes import _calculate

        # One up then one down, and their sign-reversed analogues.
        m = np.ones((4, 2, 48))
        m[0:2] *= 10.0
        m[2, :, :] = 1.0
        m[3, :, :] = 10.0
        m[3, :, 1] = 20.0
        m[1, 0, 0] = 9.99
        m[1, 1, 0] = 10.01
        m[1, 0, 2:] = 9.90
        m[1, 1, 2:] = 10.10
        z = _calculate(m, np.array([0.0, 0.0]))
        np.testing.assert_array_equal(z[:, 2], np.array([0.01, 0.01]))
