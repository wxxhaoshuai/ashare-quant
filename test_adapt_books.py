"""Check point-in-time score and cap handling with small, read-only ledger fixtures."""

import unittest
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd

from adapt import books as b


class Inputs(unittest.TestCase):
    def setUp(self):
        self.z = pd.DataFrame(
            {
                "t": [1, 1],
                "j": [0, 1],
                "code": ["A", "B"],
                "signal": "2025-01-03",
                "execute": "2025-01-06",
                "industry": "C39",
                "sample": "recent",
                "price": [0.3, 0.2],
                "combined": [0.1, 0.2],
                "route": [1.0, 2.0],
                "price_cap": 0.98,
                "combined_cap": 0.98,
                "route_cap": 0.4,
            }
        )
        self.arms = {"price": "价量", "combined": "多因子", "route": "切换"}

    def test_extra_outcomes_do_not_enter_decisions(self):
        rows = self.z.assign(gain=np.inf)
        pd.testing.assert_frame_equal(b._panel(rows, self.arms, self.z), self.z)
        for name in ("future", "gain", "route_cap", "../file", "sample"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                b._panel(rows, {**self.arms, name: "错误"}, self.z)

    def test_changed_controls_or_clock_denied(self):
        for bad in (
            self.z.iloc[::-1],
            self.z.iloc[:1],
            self.z.assign(combined=0.1),
            self.z.assign(price_cap=0.9),
            self.z.assign(combined_cap=0.4),
            self.z.assign(execute="2025-01-03"),
            self.z.assign(sample="snapshot"),
        ):
            with self.assertRaises(ValueError):
                b._panel(bad, self.arms, self.z)

    def test_malformed_caps_and_scores_denied(self):
        for bad in (
            self.z.assign(route_cap=[0.8, 0.4]),
            self.z.assign(route_cap=0.981),
            self.z.assign(route_cap=-1e-9),
            self.z.assign(route=np.nan),
            self.z.assign(route_cap=np.inf),
            self.z.assign(route=True),
            self.z.drop(columns="route_cap"),
        ):
            with self.assertRaises(ValueError):
                b._panel(bad, self.arms, self.z)


@unittest.skipUnless((b.OLD / "completed.json").is_file(), "需本地六期归档")
class RealLedger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = b.Market("all")
        cls.plan = b.design()
        cls.full, _, times = b._calendar(cls.m, cls.plan, True)
        z = pd.read_parquet(b.OLD / "scores.parquet", columns=[*b.META, "price"])
        z = z.loc[z["sample"] == "recent"].reset_index(drop=True).assign(price_cap=0.98)
        cls.data = b._prepare_arm(cls.m, z, "price", cls.plan, times, True)

    @classmethod
    def tearDownClass(cls):
        del cls.m, cls.data

    def test_controls_agree_to_fen_and_per_trade(self):
        audit = Counter()
        for mode in b.archive.SCENARIOS:
            row, book, proof = b._run(self.m, self.data, self.plan, mode, self.full)
            path = b.OLD / "ledgers" / "recent" / "price" / mode / "summary.json"
            b._control(
                "recent", "price", mode, self.full, row, book, b.read(path), audit
            )
            self.assertEqual(proof["max_difference_fen"], 0)
            self.assertEqual(row["days"], 471)
            self.assertIsNone(row["exit_day"])
        self.assertEqual((audit["matched_controls"], audit["matched_tables"]), (3, 18))

    def test_cap_changes_affect_only_present_and_future(self):
        dates = list(self.data.caps)
        variant = replace(
            self.data, caps={d: 0.98 if d < dates[40] else 0.25 for d in dates}
        )
        _, first, _ = b._run(self.m, self.data, self.plan, "standard", self.full)
        _, second, _ = b._run(self.m, variant, self.plan, "standard", self.full)
        for key in b.TABLES:
            self.assertEqual(
                [r for r in first[key] if r["date"] < dates[40]],
                [r for r in second[key] if r["date"] < dates[40]],
            )
        self.assertEqual(second["schedule"][40]["exposure"], 0.25)
        self.assertNotEqual(first["orders"], second["orders"])
        self.assertTrue(
            all(w["exposure"] == min(w["budget"], w["cap"]) for w in second["schedule"])
        )

    def test_zero_cap_has_no_fictitious_fills(self):
        data = replace(self.data, caps=dict.fromkeys(self.data.caps, 0.0))
        row, book, _ = b._run(self.m, data, self.plan, "prefunded", self.full)
        self.assertEqual(
            (row["end_fen"], row["orders"], row["risk"]["upper"]), (b.CAPITAL, 0, 0)
        )
        self.assertEqual(b._attribute(row, book, "prefunded")["net_fen"], 0)

    def test_tampering_detected(self):
        _, book, _ = b._run(self.m, self.data, self.plan, "prefunded", self.full)
        rejected = next(o for o in book["orders"] if not o["filled"])
        for entry, field, value in (
            (book["schedule"][1], "cap", 0.5),
            (book["schedule"][1], "prior_peak", 1),
            (book["targets"][0], "target_value", 0),
            (book["holdings"][0], "sellable", -1),
            (rejected, "reason", "invented"),
        ):
            prev = entry[field]
            entry[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                b._audit(self.m, self.data, "prefunded", self.full, book)
            entry[field] = prev
