"""Point-in-time and UI-export guards for the regime study, no network or live ledger."""

import unittest
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

from adapt import ARMS, EXPERTS, PLAN, observe, router
from alpha import safeguard, shadow
from alpha.common import read


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(PLAN)["learner"]

    def events(self, n=172):
        out = []
        for i in range(n):
            end = (date(2018, 1, 8) + timedelta(days=i * 7)).isoformat()
            out.append(
                {
                    "end": end,
                    "state": "rise" if i % 3 else "fall",
                    **dict(
                        zip(
                            EXPERTS,
                            [0.08, -0.02, -0.03, 0.04]
                            if i % 3
                            else [-0.06, 0.03, 0.09, 0.05],
                            strict=True,
                        )
                    ),
                }
            )
        return out

    def test_truncation_and_same_day(self):
        records = self.events()
        cutoff = records[-1]["end"]
        a = router.fit(records, cutoff, "rise", self.cfg)
        b = router.fit(records[15:-1], cutoff, "rise", self.cfg)
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[2], b[2])
        self.assertEqual(a[2]["available"], 156)
        self.assertEqual(a[2]["train_end"], records[-2]["end"])
        records[-1]["price"] = np.nan
        records[14]["combined"] = np.nan
        np.testing.assert_array_equal(
            a[0], router.fit(records, cutoff, "fall", self.cfg)[0]
        )

    def test_burn_in_equal_prior_and_floor(self):
        a, b, meta = router.fit(self.events(25), "2024-01-01", "fall", self.cfg)
        self.assertFalse(meta["active"])
        np.testing.assert_array_equal(a, np.ones(4) / 4)
        np.testing.assert_array_equal(b, a)
        a, b, meta = router.fit(self.events(26), "2024-01-01", "mixed", self.cfg)
        self.assertTrue(meta["active"])
        self.assertEqual(meta["matching"], 0)
        np.testing.assert_allclose(a, b, atol=1e-15)
        a, b, meta = router.fit(self.events(), "2024-01-01", "fall", self.cfg)
        self.assertTrue(np.all((b >= 0.05) & (b <= 0.85)))
        self.assertAlmostEqual(b.sum(), 1)
        self.assertGreater(b[2], a[2])

    def test_repair_boundaries(self):
        def state(gap=-0.02, change=0.03, breadth=0.4):
            return router.regime("stress", gap, change, breadth, 0.12, 0.23)

        self.assertEqual(state(), "repair")
        self.assertEqual(state(gap=0), "stress")
        self.assertEqual(state(change=0), "stress")
        self.assertEqual(state(breadth=0.4 - 1e-14), "repair")
        self.assertEqual(state(breadth=0.4 - 1e-8), "stress")
        with self.assertRaises(ValueError):
            state(change=np.nan)

    def test_signal_rejects_outcomes_and_misaligned_labels(self):
        x = pd.DataFrame(
            {
                "signal": ["2025-01-03"] * 2,
                "code": ["A", "B"],
                "sample": ["recent"] * 2,
                "execute": ["2025-01-06"] * 2,
                **{k: [0.01, 0.025] for k in [*EXPERTS, *router.METRICS]},
            }
        )
        y = x[["signal", "code"]].assign(end5="2025-01-13", y5=0.02, reject5="")
        router._validate(x, y)
        for a, b in [
            (x.assign(gain=0), y),
            (x, y.iloc[::-1]),
            (x, y.assign(end5="2025-01-03")),
            (x, y.assign(reject5="limit_up")),
            (x, y.assign(end5="")),
            (x.assign(price=np.inf), y),
        ]:
            with self.assertRaises(ValueError):
                router._validate(a, b)

    def test_rank_requires_eighty_percent(self):
        z = pd.DataFrame(
            {"end5": ["2021-01-11"] * 5, "y5": [1.0, 2.0, 3.0, 4.0, np.nan]}
        )
        data = np.tile(np.arange(5)[:, None], (1, 4))
        ic = router.outcome(z, np.arange(5), data, "rise", "2021-01-01", self.cfg)
        self.assertAlmostEqual(ic["price"], 1)
        z.loc[0, "y5"] = np.nan
        self.assertIsNone(
            router.outcome(z, np.arange(5), data, "rise", "2021-01-01", self.cfg)
        )
        z.loc[0, "end5"] = ""
        with self.assertRaises(ValueError):
            router.outcome(z, np.arange(5), data, "rise", "2021-01-01", self.cfg)

    def test_factorial_and_cash_controls(self):
        w, cap = router._routes(
            read(PLAN)["rules"]["stress"], router.EQUAL, np.array([0.1, 0.2, 0.3, 0.4])
        )
        self.assertEqual(set(cap), set(ARMS))
        for k in ("smart", "scale", "route"):
            self.assertEqual(cap[k], 0.40)
        np.testing.assert_array_equal(w["route"], w["mix"])
        np.testing.assert_array_equal(w["smart"], w["conditional"])
        np.testing.assert_array_equal(w["equal"], w["scale"])
        self.assertEqual(cap["flat"], 0.8)
        self.assertEqual(cap["mix"], 0.98)


class PendingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"code": [f"{i:06d}" for i in range(300)]})
        self.groups = {k: np.arange(300) < 20 for k in ARMS}
        self.record = {
            "status": "pending",
            "entry": safeguard.SESSION,
            "end": shadow.DUE[5],
            "horizon": 5,
            "snapshot": "future",
            "checksum": "test",
        }

    def evaluate(self, status, y):
        with patch.object(observe, "_snapshot", return_value=y) as loader:
            result = observe.status(
                self.frame, self.groups, {**self.record, "status": status}
            )
            self.assertEqual(loader.called, status in ("observed", "insufficient"))
        return result

    def test_no_fabricated_outcome(self):
        for status in ("pending", "need_snapshot"):
            r = self.evaluate(status, None)
            self.assertIsNone(r["used"])
            self.assertTrue(
                all(
                    v["gross"] is None and v["vs_price"] is None
                    for v in r["baskets"].values()
                )
            )
        with self.assertRaises(ValueError):
            observe.status(
                self.frame, self.groups, {**self.record, "entry": "2026-12-29"}
            )

    def test_manual_coverage_and_exact_boundary(self):
        y = np.repeat(0.02, 300)
        y[240:] = np.nan
        self.assertAlmostEqual(
            self.evaluate("observed", y)["baskets"]["price"]["gross"], 0.02
        )
        y[239] = np.nan
        self.assertIsNone(self.evaluate("insufficient", y)["baskets"]["price"]["gross"])
        with self.assertRaises(ValueError):
            self.evaluate("observed", y)
        y[:] = 0.04
        y[:4] = np.nan
        self.assertAlmostEqual(
            self.evaluate("observed", y)["baskets"]["mix"]["gross"], 0.04
        )
        y[4] = np.nan
        result = self.evaluate("observed", y)
        self.assertEqual(result["baskets"]["mix"]["used"], 15)
        self.assertIsNone(result["baskets"]["mix"]["vs_equal"])


if __name__ == "__main__":
    unittest.main()
