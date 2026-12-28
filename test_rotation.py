"""Synthetic checks and optional regression against complete local research artifacts."""

import csv
import io
import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from growth.design import load
from rotation import PLAN, REPORTS, intraday, trough
from rotation.factors import blend, prices, rank
from rotation.monitor import Session, timely
from rotation.report import accounts
from rotation.review import audit_week
from rotation.study import DONE, read

PLAN_V1 = load(PLAN)


class RotationRules(unittest.TestCase):
    def setUp(self):
        self.names = [f"c{i}" for i in range(14)]
        self.industries = ["A01甲"] * 5 + ["A02乙"] * 5 + ["A03丙"] * 4
        self.values = np.array(
            [[0.1, 0.2, 1]] * 5 + [[0, 0, 0]] * 5 + [[0.7, 0.9, 1]] * 4, dtype=float
        )

    def compute(self):
        return rank(self.names, self.industries, self.values, PLAN_V1)

    def test_small_sector_gets_no_rank(self):
        rows, peers, market = self.compute()
        self.assertEqual([x["rank"] for x in rows], [1, 2])
        self.assertEqual(market, {"A01甲": 1, "A02乙": 0})
        self.assertEqual(len(peers), 10)
        self.assertNotIn("c11", peers)

    def test_display_tie_is_not_an_extra_weight(self):
        self.values[:5] = 0
        rows, peers, market = self.compute()
        self.assertEqual([r["rank"] for r in rows], [1, 1])
        self.assertEqual(set(peers.values()), {0.5})
        self.assertEqual(set(market.values()), {0.5})

    def test_peer_factor_cannot_contain_the_stock(self):
        self.values[:5] = [
            [0, 0, 0],
            [0, 0, 0],
            [0.2, 0.2, 1],
            [-0.2, -0.2, 0],
            [0.2, 0.2, 1],
        ]
        self.values[0] = [30, 30, 1]
        a = self.compute()
        self.values[0] = [-0.99, -0.99, 0]
        b = self.compute()
        self.assertEqual(a[1]["c0"], b[1]["c0"])
        self.assertNotEqual(a[2]["A01甲"], b[2]["A01甲"])

    def test_bad_inputs_fail_closed(self):
        self.names[4] = self.names[2]
        with self.assertRaises(ValueError):
            self.compute()
        with self.assertRaises(ValueError):
            rank(self.names[:3], self.industries[:3], self.values[:3], PLAN_V1)
        with self.assertRaises(ValueError):
            blend([2, 3], [0, float("nan")], 0.30)
        with self.assertRaises(ValueError):
            blend([2, 3], [0.5, 1.01], 0.30)

    def test_original_cross_section_and_ties(self):
        x = blend([2, 4, 4, 5], [0.5, 0.5, 0.5, 0.5], 0.3)
        np.testing.assert_allclose(x, [0.15, 0.5, 0.5, 0.85])
        np.testing.assert_allclose(blend([1, 0], [0, 1], 0.3), [0.7, 0.3])

    def test_two_nonoverlapping_periods_and_no_future_input(self):
        p = SimpleNamespace(c=np.ones((65, 2)) * 100, factor=np.ones((65, 2)))
        p.c[40:60, 0] = 110
        p.c[60, 0] = 121
        p.c[61:, :] = np.nan
        p.factor[61:, :] = np.nan
        np.testing.assert_allclose(prices(p, 60, [0, 1]), [[0.1, 0.1, 1], [0, 0, 0]])
        with self.assertRaises(ValueError):
            prices(p, 59, [0])
        with self.assertRaises(ValueError):
            prices(p, 60, [1, 1])

    def test_split_does_not_create_a_false_drawdown(self):
        p = SimpleNamespace(c=np.ones((61, 1)) * 100, factor=np.ones((61, 1)))
        p.c[30:] = 50
        p.factor[30:] = 2
        np.testing.assert_array_equal(prices(p, 60, [0]), [[0, 0, 0]])

    def test_publication_lag_and_membership(self):
        self.assertFalse(timely("2024-12-31", ["2024-12-31"]))
        self.assertFalse(timely("2024-12-31", ["2024-06-30"]))
        self.assertTrue(timely("2025-01-03", ["2024-12-31"]))
        session = Session("2026-12-11", ["b", "a"])
        self.assertEqual(session.members("2026-12-11", "2026-12-11"), ["a", "b"])
        with self.assertRaises(ValueError):
            session.members("2026-12-04", "2026-12-11")


@unittest.skipUnless(DONE.exists(), "requires a completed local study")
class RotationHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = read()

    def test_all_scenarios_account_and_signals(self):
        s = self.s
        self.assertEqual(len(s["history"]), 408)
        self.assertEqual(s["dates"][-1], "2024-12-31")
        self.assertTrue(
            all(w["industry_date"] < w["signal"] < w["execute"] for w in s["history"])
        )
        self.assertEqual(sum(len(w["rows"]) for w in s["history"]), 8166)
        rows = list(accounts(s))
        self.assertEqual(len(rows), 889)
        self.assertTrue(all(len(r) == len(rows[0]) for r in rows))

    def test_comparison_and_exposure(self):
        pair = self.s["result"]["peaks_leader"]["standard"]
        self.assertEqual(
            [len(pair[mode]["summary"]["hits"]) for mode in ["original", "rotation"]],
            [17, 15],
        )
        for mode in pair.values():
            self.assertTrue(
                all(sum(w["amounts"].values()) == w["market"] for w in mode["weekly"])
            )
            self.assertEqual(mode["proof"]["max_difference_fen"], 0)
        self.assertGreater(
            pair["rotation"]["full"]["cagr"], pair["original"]["full"]["cagr"]
        )
        self.assertLess(
            pair["rotation"]["summary"]["median"], pair["original"]["summary"]["median"]
        )

    @unittest.skipUnless(
        intraday.DEST.exists() and trough.DEST.exists(), "optional intraday audit"
    )
    def test_no_credit_for_conflicting_minutes(self):
        r = intraday.check(self.s)["results"]["standard"]
        v = trough.check()
        self.assertLess(r["lower"], 0.25)
        self.assertGreater(r["upper"], 0.25)
        self.assertLess(r["upper"], r["prior_upper"])
        self.assertEqual(v["upper"], r["upper"])
        self.assertFalse(v["applied"])
        self.assertEqual(
            (v["price_conflicts"], v["volume_conflicts"], v["pairs"]), (12, 30, 30)
        )

    def test_mutated_vintage_is_rejected(self):
        test = deepcopy(self.s["history"][0])
        test["industry_date"] = test["signal"]
        with self.assertRaises(ValueError):
            audit_week(SimpleNamespace(sectors={"2016-09-30": {}}), test, {}, PLAN_V1)

    @unittest.skipUnless(
        (REPORTS / "rotation_accounts.csv").exists(), "requires reports"
    )
    def test_reported_rows_and_isolation(self):
        weeks = load(REPORTS / "rotation_latest.json")
        self.assertTrue(weeks["simulation_only"])
        self.assertFalse(weeks["broker_enabled"])
        self.assertIsNone(weeks["week"]["execute"])
        text = (REPORTS / "rotation_accounts.csv").read_text(encoding="utf-8-sig")
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(len(rows), 889)
        self.assertNotIn("2025-", text)
        self.assertNotIn("2026-", text)


if __name__ == "__main__":
    unittest.main()
