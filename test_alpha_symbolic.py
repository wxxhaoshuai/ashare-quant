"""Numerical, leakage, reproducibility and isolation checks for symbolic mining."""

import copy
import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alpha import gpu5090, gpu_worker, symbolic_check
from alpha import symbolic as gp

FEATURES = ["turn_ratio", "CORR20", "d_lift", "d_absorb", "d_churn", "d_recovery"]
SMALL = {
    "population": 30,
    "generations": 3,
    "keep": 4,
    "min_names": 10,
    "folds": 4,
    "seed": 991,
}


def example():
    rng = np.random.default_rng(820)
    times = pd.date_range("2018-01-01", periods=16, freq="W-FRI").strftime("%Y-%m-%d")
    rows = [
        (d, f"sh.60{j:04d}", f"G{j % 4}")
        for i, d in enumerate(times)
        for j in range(32 + i % 3)
    ]
    frame = pd.DataFrame(rows, columns=["signal", "code", "industry"])
    for k in FEATURES:
        frame[k] = rng.uniform(-1, 1, len(frame)).round(1)
    frame["y"] = (
        0.15 * frame["turn_ratio"]
        - 0.16 * frame["d_lift"]
        + 0.08 * frame["d_absorb"]
        + 0.2 * frame["d_recovery"] * frame["d_churn"]
    )
    frame["y"] = frame["y"].round(2)
    frame.loc[frame.index % 23 == 0, "d_lift"] = np.nan
    frame.loc[frame.index % 19 == 0, "y"] = np.nan
    return frame


class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = example()
        cls.book = gp.mine(cls.x, FEATURES, config=SMALL)

    def test_canonical_replay_and_all_trials(self):
        b = self.book
        same = gp.mine(
            self.x.sample(frac=1, random_state=5), FEATURES.copy(), config=SMALL
        )
        self.assertEqual(b, same)
        self.assertEqual(b, json.loads(json.dumps(b, allow_nan=False)))
        self.assertEqual(b["attempts"], 90)
        self.assertEqual(len({r["formula"] for r in b["trials"]}), 90)
        self.assertEqual(set(b["operations"]), {"random", "mutation", "crossover"})
        self.assertGreater(len(b["selected"]), 0)
        self.assertEqual(gp.verify(self.x, b), gp._digest(b))
        edited = copy.deepcopy(b)
        edited["trials"][-1]["ic"] = 12345
        self.assertRaises(ValueError, gp.verify, self.x, edited)

    def test_ordinary_formula_and_spearman(self):
        b = self.book
        result = gp.transform(self.x, b)
        x = self.x.assign(gp=result.gp_01)
        first = b["selected"][0]
        trial = next(r for r in b["trials"] if r["id"] == first["trial"])
        corr = []
        for _, block in x.groupby("signal"):
            z = block.dropna(subset=["y", "gp"])
            corr.append(spearmanr(z.y, z.gp).statistic)
        np.testing.assert_allclose(corr, trial["weekly_ic"], atol=6e-13, rtol=0)
        self.assertEqual(gp.catalog(b)["gp_01"]["direction"], np.sign(np.mean(corr)))
        self.assertEqual(first["direction"], trial["direction"])
        self.assertLessEqual(first["correlation"], gp.DEFAULTS["max_corr"])
        for r in b["selected"]:
            self.assertGreater(r["score"], 0)
            self.assertLessEqual(r["nodes"], gp.DEFAULTS["max_nodes"])
            self.assertEqual(len(r["fold_ic"]), SMALL["folds"])
            self.assertGreaterEqual(r["coverage"], gp.DEFAULTS["min_coverage"])

    def test_transform_same_day_only_and_repeated_index(self):
        x = self.x.sample(frac=1, random_state=9)
        expected = gp.transform(x, self.book)
        first = x.signal.min()
        altered = x.copy()
        altered.loc[altered.signal != first, FEATURES] = -999
        altered["y"] = "poison"
        altered["gain"] = np.inf
        subset = altered[altered.signal == first]
        pd.testing.assert_frame_equal(
            gp.transform(subset, self.book), expected.loc[subset.index]
        )
        pd.testing.assert_frame_equal(
            gp.transform(altered, self.book).loc[subset.index],
            expected.loc[subset.index],
        )
        x.index = np.arange(len(x)) % 3
        self.assertTrue(
            gp.transform(x.drop(columns="y"), self.book).index.equals(x.index)
        )

    def test_coverage_failure_is_recorded(self):
        x = self.x.copy()
        x[FEATURES] = np.nan
        book = gp.mine(x, FEATURES, config=SMALL)
        self.assertFalse(book["selected"])
        self.assertTrue(all(r["reason"] for r in book["trials"]))
        self.assertTrue(all(r["score"] is None for r in book["trials"]))
        self.assertEqual(gp.transform(x, book).shape, (len(x), 0))
        self.assertRaises(ValueError, gp.mine, x.assign(y=0), FEATURES, config=SMALL)
        self.assertRaises(
            ValueError, gp.mine, x.assign(y=np.nan), FEATURES, config=SMALL
        )

    def test_refuse_unapproved_columns_dates_and_payloads(self):
        for col in (
            "y",
            "gain",
            "code",
            "signal",
            "industry",
            "d_y",
            "d_future",
            "d_ret_5",
            "d_gain",
            "__import__",
        ):
            with self.subTest(col=col), self.assertRaises(ValueError):
                gp.mine(self.x, [*FEATURES, col], config=SMALL)
        for frame in (
            pd.concat([self.x, self.x.iloc[:1]]),
            self.x.assign(future=0),
            self.x.assign(y=np.inf),
            self.x.assign(turn_ratio=-np.inf),
            self.x.assign(y=-2),
            self.x.assign(industry=""),
            self.x.assign(signal="2018-02-30"),
            self.x.assign(signal=self.x.signal.str.replace("2018", "2022")),
        ):
            self.assertRaises(ValueError, gp.mine, frame, FEATURES, config=SMALL)
        self.assertRaises(
            ValueError, gp.mine, self.x, FEATURES, config={"max_depth": 10000}
        )
        self.assertRaises(ValueError, gp.mine, self.x, FEATURES, config={"seed": True})
        self.assertRaises(ValueError, gp.mine, self.x, FEATURES, device="external")
        for modified in (
            ["__import__", "system"],
            ["mean", "CORR20", "y"],
            ["mean", "CORR20", "CORR20"],
        ):
            altered = copy.deepcopy(self.book)
            altered["selected"][0]["tree"] = modified
            self.assertRaises(ValueError, gp.transform, self.x, altered)

    def test_horizon_guard(self):
        late = self.x.iloc[:31].copy()
        late["signal"] = "2021-12-03"
        joined = pd.concat([self.x, late], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "到期"):
            gp.mine(joined, FEATURES, config=SMALL)
        joined.loc[joined.signal == "2021-12-03", "y"] = np.nan
        tail = gp.mine(joined, FEATURES, config=SMALL)
        self.assertEqual(tail["selected"], self.book["selected"])

    def test_unique_rank_and_complexity(self):
        x = np.array([[1.0, 2.0, 2.0, np.nan, 4.0]])
        np.testing.assert_allclose(gp._scaled(x), [[-0.75, 0.0, 0.0, np.nan, 0.75]])
        mask = np.ones_like(x, dtype=bool)
        self.assertEqual(gp._weekly_ranks(x, mask)[1], gp._weekly_ranks(-x, mask)[1])
        # Same trend across the entire batch has exactly zero independent rank information.
        self.assertTrue(np.isnan(gp._ic(x, np.ones_like(x), 3)).all())
        self.assertTrue(np.isnan(gp._ic(x, x, 5)).all())
        for r in self.book["trials"]:
            self.assertLessEqual(r["depth"], gp.DEFAULTS["max_depth"])
            if r["score"] is not None:
                predicted = (
                    0.7 * abs(r["ic"])
                    + 0.3 * min(r["direction"] * x for x in r["fold_ic"])
                    - 0.001 * (r["nodes"] - 1)
                    - 0.02 * (1 - r["coverage"])
                )
                self.assertAlmostEqual(predicted, r["score"], 11)


class GuardedTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = example()
        cls.result = gp.mine(cls.frame, FEATURES, config=SMALL)

    def test_scipy_all_scores_and_similarity(self):
        audit = symbolic_check.check(
            self.frame.sample(frac=1, random_state=6), self.result
        )
        self.assertEqual(audit["status"], "checked")
        self.assertEqual(audit["trials"], 90)
        k = len(self.result["selected"])
        self.assertEqual(
            audit["similarity_comparisons"], k * len(FEATURES) + k * (k - 1) // 2
        )
        self.assertEqual(audit, json.loads(json.dumps(audit, allow_nan=False)))
        changed = copy.deepcopy(self.result)
        changed["trials"][0]["weekly_ic"][0] = 123
        self.assertRaises(ValueError, symbolic_check.check, self.frame, changed)
        self.assertRaises(
            ValueError, symbolic_check.check, self.frame.assign(y=0), self.result
        )

    def test_scipy_missing_scores(self):
        x = self.frame.copy()
        x[FEATURES] = np.nan
        model = gp.mine(x, FEATURES, config=SMALL)
        self.assertEqual(symbolic_check.check(x, model)["pairs_checked"], 0)

    def test_busy_or_unavailable_device(self):
        base = {
            "name": "NVIDIA GeForce RTX 5090",
            "free_mib": 8600,
            "total_mib": 32607,
            "utilization_pct": 0,
        }
        self.assertTrue(gpu5090._idle(base))
        for change in [{"name": "Other"}, {"utilization_pct": 100}, {"free_mib": 3000}]:
            self.assertFalse(gpu5090._idle(base | change))
        with patch.object(gpu5090, "probe", return_value={"status": "busy"}):
            self.assertEqual(gpu5090.audit(None, None), {"status": "busy"})
        with patch.object(gpu5090.sys, "platform", "darwin"):
            self.assertEqual(gpu5090.audit(None, None)["status"], "unavailable")

    def test_local_arrays_and_changed_inputs(self):
        x, y, trees = gpu5090._arrays(self.frame, self.result)
        self.assertEqual(x.shape[1:], y.shape)
        self.assertEqual(len(x), len(FEATURES))
        self.assertLess(np.nanmax(np.abs(x)), 1.0)
        self.assertTrue((y[np.isfinite(y)] > 0).all())
        self.assertEqual(len(trees), self.result["attempts"])
        self.assertRaises(
            ValueError, gpu5090._arrays, self.frame.assign(y=0.5), self.result
        )

    def test_reject_changed_gpu_results(self):
        ic = np.array([r["weekly_ic"] for r in self.result["trials"]], dtype=float)
        self.assertEqual(gpu5090._compare(ic, self.result)["max_error"], 0)
        ic[0, 0] = 123
        self.assertRaises(ValueError, gpu5090._compare, ic, self.result)

    @unittest.skipUnless(find_spec("torch") is not None, "PyTorch is optional")
    def test_worker_cpu_and_scipy_agree(self):
        import torch

        x, y, trees = gpu5090._arrays(self.frame, self.result)
        calculated = gpu_worker.calculate(
            torch,
            torch.from_numpy(x),
            torch.from_numpy(y),
            trees,
            self.result["config"]["min_names"],
        )
        self.assertLess(gpu5090._compare(calculated, self.result)["max_error"], 1e-11)
