"""Scalar checks for the old-model input diagnostic and its multiple tests."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from factor_review import one_week, simultaneous
from flow import REPORT


class RankTests(unittest.TestCase):
    def test_missing_ties_and_single_member_sectors(self):
        x = np.array(
            [
                [0, 1, 2],
                [0, 2, 2],
                [2, np.nan, 2],
                [3, 4, 2],
                [4, 5, 2],
                [5, 6, 2],
                [6, 9, 2],
            ],
            float,
        )
        y = np.array([1, 0, 0, 2, 7, np.nan, -3], float)
        labels = np.array(["a", "a", "b", "c", "c", "c", "d"])
        raw, adj, _, _, pool, n = one_week(x, y, labels)
        self.assertEqual(n.tolist(), [6, 5, 6])
        self.assertTrue(np.isnan(raw[2]) and np.isnan(adj[2]))
        for j in range(2):
            good = np.isfinite(y) & np.isfinite(x[:, j])
            self.assertAlmostEqual(raw[j], spearmanr(x[good, j], y[good]).statistic)
            self.assertAlmostEqual(pool[j], y[good].mean())
            ranked = pd.DataFrame({"x": x[good, j], "y": y[good]}).rank()
            residual = ranked - ranked.groupby(labels[good]).transform("mean")
            self.assertAlmostEqual(adj[j], residual.x.corr(residual.y))

    def test_group_edges_are_strict_and_ties_not_broken_by_code(self):
        y = np.arange(10, dtype=float)
        # Four tied lows have midpoint percentile 20%, so all four are excluded.
        vals = np.array([0, 0, 0, 0, 2, 3, 4, 5, 6, 6], float)
        x = np.column_stack((y, vals))
        g = np.repeat(["a", "b"], 5)
        rows = one_week(x, y, g)
        self.assertEqual(rows[2, 0], 0.5)
        self.assertEqual(rows[3, 0], 8.5)
        self.assertTrue(np.isnan(rows[2, 1]))
        self.assertEqual(rows[3, 1], 8.5)
        np.testing.assert_allclose(
            rows, one_week(x[::-1], y[::-1], g[::-1]), equal_nan=True
        )

    def test_bootstrap_order_and_duplicate_inputs(self):
        rng = np.random.default_rng(16)
        a = rng.normal(size=(69, 3))
        low, high = simultaneous(a, 8, draws=1000)
        augmented = np.column_stack([a[:, 2], a[:, 1], a[:, 0], a[:, 1]])
        lo, hi = simultaneous(augmented, 8, draws=1000)
        np.testing.assert_allclose(low, lo[[2, 1, 0]])
        np.testing.assert_allclose(high, hi[[2, 1, 0]])
        np.testing.assert_allclose((low + high) / 2, a.mean(axis=0))
        self.assertTrue(np.all(high > low))
        with self.assertRaises(ValueError):
            simultaneous(np.ones((44, 2)), 13)
        a[5, 2] = np.nan
        with self.assertRaises(ValueError):
            simultaneous(a, 13)

    @unittest.skipUnless((REPORT / "factor_inputs.csv").is_file(), "无旧因子复查")
    def test_catalog_coverage(self):
        z = pd.read_csv(REPORT / "factor_inputs.csv")
        self.assertEqual(
            z["组别"].value_counts().to_dict(),
            {"Alpha158": 158, "扩展项": 15, "组合评分": 7},
        )
        self.assertEqual(
            set(z.loc[z["三种分块都不跨零"] == "是", "指标"]),
            {
                "CORR5",
                "CORR10",
                "CORR20",
                "CORR30",
                "CORD20",
                "CORD30",
                "CORD60",
                "turn_20",
            },
        )
        self.assertTrue(
            z.loc[z["组别"] != "组合评分", "增强模型使用次数_共102次"]
            .between(1, 102)
            .all()
        )
        self.assertEqual(len(pd.read_csv(REPORT / "factor_ic.csv")), 404)
