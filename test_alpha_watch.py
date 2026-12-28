"""No return-based selection, no substitutions and no access to immature observations."""

import unittest
from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha import extra_watch as study
from alpha import shadow
from forward.clock_cn import CN


class IndependentRanks(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame(
            {
                "code": ["b", "c", "d", "a", "e"],
                "industry": ["x", "y", "x", "x", "y"],
                "signal": study.safeguard.SIGNAL,
                "execute": study.safeguard.SESSION,
                "price": [10, 8, 7, 10, 5],
                "rank_price": [2, 3, 4, 1, 5],
                "member_price": [False, True, False, True, False],
                "a": [0.2, 0.1, 0.5, 0.8, np.nan],
                "b": [0.2, 0.1, 0.5, np.nan, np.nan],
            }
        )
        self.cat = {k: {"direction": -1, "family": "daily"} for k in ["a", "b"]}
        self.policy = {"positions": 2, "industry_limit": 1, "keep_rank": 0}
        self.cfg = {"extra": 0.2, "minimum_coverage": 0.8}

    def test_dates_missing_direction_ties_and_sector_cap(self):
        z, c = study.compute(self.x, self.cat, self.policy, self.cfg)
        self.assertTrue(c["a"]["active"])
        self.assertEqual(c["b"]["used"], 0)
        self.assertEqual(c["b"]["changed"], 0)
        self.assertEqual(c["b"]["overlap"], 2)
        first = z[z.factor == "a"].set_index("code")
        self.assertEqual(set(first[first.member_single].index), {"b", "c"})
        self.assertEqual(first.loc["e", "score"], 0.1)
        with self.assertRaisesRegex(ValueError, "未来"):
            study.compute(self.x.assign(y20=0), self.cat, self.policy, self.cfg)

    def test_matched_sets_missing_outcomes_do_not_cause_reselection(self):
        z, _ = study.compute(self.x, self.cat, self.policy, self.cfg)
        u = z[z.factor == "a"]
        y = pd.Series({"e": 2.0, "a": 0.01, "b": 0.05, "c": 0.02, "d": 1.9})
        self.assertAlmostEqual(study.outcome(u, y, 0.8)["difference"], 0.02)
        self.assertIsNone(study.outcome(z[z.factor == "b"], y, 0.8)["difference"])
        y.loc["b"] = np.nan
        self.assertIsNone(study.outcome(u, y, 0.8)["single"]["gross"])
        self.assertIsNone(study.outcome(u, y, 0.8)["difference"])
        with self.assertRaisesRegex(ValueError, "错位"):
            study.outcome(u, y.drop("b"), 0.8)

    def test_after_deadline_cannot_recreate_the_registration(self):
        with (
            patch.object(study, "ROOT") as root,
            patch.object(
                study, "now", return_value=datetime(2026, 12, 28, 9, 30, tzinfo=CN)
            ),
        ):
            root.exists.return_value = False
            with self.assertRaisesRegex(ValueError, "禁止补登记"):
                study.publish()

    def test_maturity_and_reference_are_verified_before_observation(self):
        z, _ = study.compute(self.x, self.cat, self.policy, self.cfg)
        t = {"entry": study.safeguard.SESSION, "single": {"a": {}}, "required": 0.8}
        r = {
            "status": "observed",
            "entry": t["entry"],
            "end": shadow.DUE[5],
            "horizon": 5,
            "snapshot": "check",
            "checksum": "ABC",
            "baskets": {"price": {"eligible": 2, "used": 2, "gross": 0.0}},
        }
        with (
            patch.object(study, "check", return_value=(z, t)),
            patch.object(study, "now") as clock,
            patch("forward.daily.verify") as verify,
            patch("forward.daily.read", return_value=(None, None, {"sha256": "ABC"})),
            patch.object(shadow, "outcome", return_value=np.zeros(5)),
        ):
            clock.return_value = datetime(2027, 1, 5, 14, 59, tzinfo=CN)
            self.assertEqual(study.compare("a", [{"status": "pending"}])[1], {})
            with self.assertRaisesRegex(ValueError, "尚未到期"):
                study.compare("a", [r])
            verify.assert_not_called()
            clock.return_value = datetime(2027, 1, 5, 15, 1, tzinfo=CN)
            self.assertEqual(study.compare("a", [r])[1][5]["difference"], 0.0)
            with self.assertRaisesRegex(ValueError, "不同"):
                study.compare("a", [dict(r, checksum="bad")])
            r["baskets"]["price"]["used"] = 1
            with self.assertRaisesRegex(ValueError, "基线"):
                study.compare("a", [r])

    @unittest.skipUnless(shadow.TABLE.is_file(), "无 12 月 25 日封存信号")
    def test_all_scores_against_independent_average_ranks(self):
        from alpha import design, training
        from alpha.common import read

        x = pd.read_parquet(shadow.TABLE).set_index("code")
        cat = design.catalog(read(training.SEARCH))
        z, m = study.build()
        baseline = (x.price.rank() - 0.5) / len(x)
        for k, r in m["single"].items():
            col = x[k] * cat[k]["direction"]
            active = col.count() >= 240
            self.assertEqual(r["active"], active)
            expected = baseline
            if active:
                nxt = (col.rank() - 0.5) / col.count()
                expected = 0.8 * baseline + 0.2 * nxt.fillna(baseline)
            actual = z[z.factor == k].set_index("code").loc[x.index]
            np.testing.assert_allclose(expected, actual.score, rtol=0, atol=1e-15)
            self.assertEqual(r["selected"], 20)
            by_ind = x.industry.loc[actual.member_single].value_counts()
            self.assertLessEqual(by_ind.max(), 4)
