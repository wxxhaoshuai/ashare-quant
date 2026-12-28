"""Small independent computations for timing, ranks, neutralization and uncertainty."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from alpha import PLAN, blend
from alpha import validation as v
from alpha.common import read

SPEC = read(PLAN)["evaluation"]


class ValidationTests(unittest.TestCase):
    def test_residual_against_explicit_dummies(self):
        rng = np.random.default_rng(123)
        industry = np.repeat(np.arange(15), 12)
        x = rng.integers(-7, 9, (180, 5)).astype(float)
        y = rng.normal(size=180)
        c = rng.normal(size=(180, 5))
        c[:, 3] = c[:, 0]
        x[:, 2] = c[:, 2]
        ranks = rankdata(np.column_stack((x, y)), axis=0)
        controls = np.column_stack((np.eye(15)[industry], rankdata(c, axis=0)))
        fit = ranks - controls @ (np.linalg.pinv(controls) @ ranks)
        truth = [np.corrcoef(fit[:, i], fit[:, -1])[0, 1] for i in (0, 1, 3, 4)]
        got = v.cross(x, y, industry, c, SPEC)
        self.assertTrue(np.isnan(got["residual"][2]))
        np.testing.assert_allclose(got["residual"][[0, 1, 3, 4]], truth, atol=1e-11)
        self.assertAlmostEqual(got["ic"][1], spearmanr(x[:, 1], y).statistic)

    def test_history_does_not_select_by_endpoint_availability(self):
        x = np.arange(150.0)[:, None]
        y = np.arange(150.0, dtype=float)
        y[125:130] = np.nan
        outcome = v._baskets(x, y, 0.8, 0.2)
        self.assertEqual(outcome["top_n"][0], 30)
        self.assertEqual(outcome["top_seen"][0], 25)
        self.assertAlmostEqual(outcome["top"][0], np.nanmean(y[120:]))
        y[130:133] = np.nan
        missing = v._baskets(x, y, 0.8, 0.2)
        self.assertEqual(missing["top_n"][0], 30)
        self.assertTrue(np.isnan(missing["spread"][0]))
        y[130:133] = 500
        x[110:136] = 110
        result = v._baskets(x, y, 0.8, 0.2)
        self.assertIn(int(result["top_n"][0]), [14, 40])
        x[:] = 2
        self.assertEqual(v._baskets(x, y, 0.8, 0.2)["top_n"][0], 0)

    def test_missing_and_thin_industries(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(150, 3))
        x[:31, 1] = np.nan
        x[:, 2] = np.nan
        I = np.r_[np.arange(50), np.full(100, 51)]
        result = v.cross(x, rng.normal(size=150), I, rng.normal(size=(150, 5)), SPEC)
        self.assertEqual(result["partial_n"][0], 100)
        self.assertTrue(np.isnan(result["residual"]).all())
        self.assertTrue(np.isfinite(result["ic"][0]))
        self.assertTrue(np.isnan(result["ic"][1:]).all())
        self.assertTrue(np.isnan(result["spread"][1:]).all())

    def test_calendar_weights_against_naive_sampler(self):
        n, b, r = 83, 13, 199
        w = v.weights(n, b, r, 732)
        np.testing.assert_array_equal(w.sum(axis=1), n)
        rng = np.random.default_rng(732)
        starts = rng.integers(0, n, (r, 7))
        indices = np.array(
            [[j % n for s in row for j in range(s, s + b)][:n] for row in starts]
        )
        truth = np.stack([np.bincount(ix, minlength=n) for ix in indices])
        np.testing.assert_array_equal(w, truth)
        data = rng.normal(size=(n, 4))
        data[10:14, 1] = np.nan
        data[:20, 2] = np.nan
        data[:, 3] = 1
        lo, hi, se, meta = v.bootstrap(data, b, dict(SPEC, replications=r), 732)
        z = np.nanmean(data[indices, :2], axis=1)
        err = z.std(0, ddof=1)
        mean = np.nanmean(data[:, :2], axis=0)
        cutoff = np.quantile(
            np.max(np.abs((z - mean) / err), axis=1), 0.95, method="higher"
        )
        self.assertEqual(meta["eligible"], 3)
        self.assertEqual(meta["effective"], 2)
        self.assertAlmostEqual(meta["critical"], cutoff)
        np.testing.assert_allclose(lo[:2], mean - cutoff * err)
        np.testing.assert_allclose(hi[:2], mean + cutoff * err)
        np.testing.assert_allclose(se[:2], err)
        self.assertTrue(np.isnan(lo[2:]).all())

    def test_recent_only_indicator_cannot_pass(self):
        # All other gates are deliberately favorable to test the two-period condition.
        rng = np.random.default_rng(8)
        cat = {
            k: {"direction": 1}
            for k in ("stable", "late", "flat", "negative", "weakgroup")
        }
        rows = []
        for sample in blend.SAMPLES:
            for i in range(80):
                for k in cat:
                    x = rng.normal(0.3, 0.05)
                    if k == "late" and sample == "validation":
                        x = np.nan
                    if k == "flat":
                        x = 0.30
                    if k == "negative" and sample == "recent":
                        x = -x
                    spread = -0.1 if k == "weakgroup" else 0.1
                    rows.append(
                        {
                            "epoch": sample,
                            "horizon": 20,
                            "factor": k,
                            "signal": str(i),
                            "year": "x",
                            "state": "mixed",
                            "size": 125,
                            "available": 124,
                            "paired": 123,
                            "partial_n": 120,
                            "ic": x,
                            "residual": x,
                            "top": 0.3,
                            "bottom": 0.2,
                            "spread": spread,
                            "pool": 0.25,
                            "edge": 0.05,
                        }
                    )
        result = v.summarize(pd.DataFrame(rows), cat, dict(SPEC, replications=500))
        self.assertEqual(result["passed"], ["stable"])
        self.assertIn(["recent", "spread"], result["checks"]["weakgroup"]["issues"])
        self.assertIn(["validation", "coverage"], result["checks"]["late"]["issues"])

    def test_paired_sign_and_midranks(self):
        x = np.arange(150.0)
        x[:3] = 0
        x[12] = np.nan
        y = np.sin(np.arange(150.0))
        y[9] = np.nan
        z = np.column_stack((x, -x, x**3))
        result = v.cross(z, y, np.repeat("同一行业", 150), np.ones((150, 4)), SPEC)
        truth = spearmanr(x, y, nan_policy="omit").statistic
        np.testing.assert_allclose(result["ic"], [truth, -truth, truth], atol=1e-13)
        np.testing.assert_allclose(result["residual"], result["ic"], atol=1e-12)
        self.assertAlmostEqual(result["spread"][0], -result["spread"][1])
        self.assertTrue(np.isnan(blend.midranks(z)[12, :]).all())


class BlendTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(PLAN)["mix"]
        self.cat = {
            f"{k}{i}": {"family": v, "direction": 1 if i % 2 == 0 else -1}
            for k, v in self.cfg["families"].items()
            for i in range(5)
        }
        self.names = list(self.cat)
        self.x = pd.DataFrame(
            {
                "t": 100,
                "j": np.arange(10),
                "code": np.arange(10).astype(str),
                "signal": "Q",
                "execute": "R",
                "sample": "dev",
                "epoch": "validation",
                "state": "rise",
                "industry": "同业",
                "price": np.arange(10, dtype=float),
            }
        )
        for n in self.names:
            self.x[n] = -self.x.price * self.cat[n]["direction"]

    def test_missing_group_and_fixed_weight(self):
        self.x.loc[:2, self.names[:3]] = np.nan
        self.x.loc[:1, self.names[5:8]] = np.nan
        scores, a = blend.scores(self.x, self.cat, self.cfg)
        raw = (np.arange(10) + 0.5) / 10
        np.testing.assert_allclose(scores.daily_mix, raw)
        np.testing.assert_allclose(scores.genetic_mix[:2], raw[:2])
        np.testing.assert_allclose(scores.money_mix, 0.8 * raw + 0.2 * (1 - raw))
        np.testing.assert_allclose(
            scores.all_mix, scores[list(self.cfg["families"])].mean(axis=1)
        )
        self.assertEqual(a.used.tolist(), [0, 8, 10, 10])

    def test_extra_week_and_future_columns(self):
        first, _ = blend.scores(self.x, self.cat, self.cfg)
        y = self.x.copy()
        y["signal"] = "U"
        y[self.names] *= -35
        z = pd.concat([self.x, y], ignore_index=True)
        second, _ = blend.scores(z, self.cat, self.cfg)
        pd.testing.assert_frame_equal(first, second.iloc[:10], check_exact=True)
        with self.assertRaisesRegex(ValueError, "未来"):
            blend.scores(z.assign(y20=99), self.cat, self.cfg)

    def test_cost_and_coverage_gate(self):
        _, data = blend.scores(self.x, self.cat, self.cfg)
        data = pd.concat([data, data.assign(epoch="recent")])
        rows = [
            {
                "arm": k,
                "sample": s,
                "scenario": c,
                "net_fen": 1,
                "vs_price": 0.01,
                "open_within": True,
                "upper_within": True,
            }
            for k in blend.ARMS
            for s in blend.SAMPLES
            for c in ("standard", "double", "prefunded")
        ]
        check = blend.report(data, {"accounts": rows}, read(PLAN))
        self.assertEqual(len(check["passed"]), 5)
        rows[-2]["upper_within"] = False
        data.loc[data.arm.eq("micro_mix"), "active"] = False
        check = blend.report(data, {"accounts": rows}, read(PLAN))
        self.assertNotIn("all_mix", check["passed"])
        self.assertNotIn("micro_mix", check["passed"])
        self.assertIn(
            ["recent", "double", "upper"], check["checks"]["all_mix"]["issues"]
        )


if __name__ == "__main__":
    unittest.main()
