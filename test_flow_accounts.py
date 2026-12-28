"""Cash-flow, event-clock and frozen-baseline checks for the common flow adapter."""

import unittest
from collections import Counter

import numpy as np
import pandas as pd

from features import Market
from flow.accounts import FIELDS, campaign
from growth.design import load
from growth.inputs import market
from growth.study import INDEX, completed
from ingest import DATA, ROOT

RECENT = DATA / "all/scores.parquet"


@unittest.skipUnless(INDEX.is_file() and RECENT.is_file(), "需本地近期行情和二期归档")
class Recent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market("all")
        cls.z = pd.read_parquet(RECENT, columns=[*FIELDS, "defensive"])

    def test_fresh_cash_short_span_and_three_charge_scenarios(self):
        before = self.m.cfg.copy()
        for scenario, end in (
            ("standard", 99_497_668),
            ("double", 98_595_882),
            ("prefunded", 100_707_589),
        ):
            with self.subTest(scenario=scenario):
                result, book = campaign(
                    self.m, self.z, "defensive", scenario, recent=True
                )
                self.assertEqual(before, self.m.cfg)
                self.assertEqual(result["trials"], [])
                self.assertEqual(result["audit"]["accounts"], 1)
                self.assertEqual(result["audit"]["max_difference_fen"], 0)
                row = result["full"]
                self.assertEqual(
                    (row["anchor"], row["first"], row["last"]),
                    ("2024-12-31", "2025-01-02", "2026-12-11"),
                )
                self.assertEqual((row["days"], row["weeks"]), (471, 100))
                self.assertEqual((row["start_fen"], row["end_fen"]), (100_000_000, end))
                self.assertIsNone(row["exit_day"])
                self.assertFalse(
                    row["qualified"] or row["cash_goal"] or row["conservative"]
                )
                self.assertEqual(book["nav"][0]["positions"], 0)
                self.assertEqual(book["nav"][-1]["equity"], end)
                self.assertEqual(book["schedule"][0]["signal"], "2025-01-03")
                self.assertEqual(book["schedule"][0]["date"], "2025-01-06")
                self.assertTrue(all(x["target_count"] == 20 for x in book["schedule"]))
                self.assertGreaterEqual(row["risk"]["drawdown"], row["drawdown"])
                self.assertGreaterEqual(row["risk"]["upper"], row["risk"]["drawdown"])

    def test_rejects_misaligned_or_unusable_inputs(self):
        for column, value in (
            ("signal", "2025-01-06"),
            ("execute", "2025-01-03"),
            ("j", -1),
            ("industry", "错位行业"),
            ("defensive", np.nan),
        ):
            with self.subTest(column=column), self.assertRaises(ValueError):
                sample = self.z.copy()
                sample.loc[0, column] = value
                campaign(self.m, sample, "defensive", "standard", recent=True)
        for sample in (
            self.z.iloc[1:],
            self.z.loc[self.z.t != self.z.t.min()],
            self.z.iloc[::-1],
            self.z.assign(defensive=self.z.defensive.astype(str)),
        ):
            with self.assertRaises(ValueError):
                campaign(self.m, sample, "defensive", "standard", recent=True)
        with self.assertRaises(ValueError):
            campaign(self.m, self.z, "defensive", "standard")

    def test_ignores_unused_columns_and_old_indices(self):
        shifted = self.z.copy()
        shifted.index += 100_000
        shifted["outcome"] = np.nan
        shifted["index_vol"] = -1
        shifted["strong"] = False
        shifted["breadth"] = 999
        result, book = campaign(self.m, shifted, "defensive", "standard", recent=True)
        self.assertEqual(result["full"]["end_fen"], 99_497_668)
        self.assertTrue(
            all(
                0 <= w["breadth"] <= 1 and w["index_vol"] >= 0 for w in book["schedule"]
            )
        )

    def test_conversion_entitlements_are_carried_and_locked(self):
        # Artificial priority specifically exercises all three vintage conversions.
        events = load(ROOT / "conversions.json")
        scores = self.z.copy()
        scores.loc[scores.code.isin([e["old"] for e in events]), "defensive"] = 2.0
        _, book = campaign(self.m, scores, "defensive", "standard", recent=True)
        flow = [f for f in book["distributions"] if f["kind"] != "distribution"]
        self.assertEqual(len(flow), 6)
        for e, old, new in zip(events, flow[::2], flow[1::2], strict=True):
            self.assertEqual((old["code"], new["code"]), (e["old"], e["new"]))
            self.assertEqual(old["shares"], -old["delta"])
            self.assertEqual(new["listed"], e["tradeable"])
            marks = [
                h
                for h in book["holdings"]
                if h["code"] == e["new"]
                and e["effective"] <= h["date"] < e["tradeable"]
            ]
            self.assertTrue(marks)
            self.assertTrue(
                all(h["shares"] - h["sellable"] >= new["delta"] for h in marks)
            )


@unittest.skipUnless(INDEX.is_file(), "需二期基准账本")
class FrozenControl(unittest.TestCase):
    def test_restores_74_accounts_to_the_fen(self):
        m = market()
        folder, ref, _ = completed()
        z = pd.read_parquet(folder / "scores.parquet")
        result, book = campaign(m, z[[*FIELDS, "price"]], "price", "standard", ref=ref)
        self.assertEqual(result["audit"]["accounts"], 74)
        self.assertEqual(result["audit"]["max_difference_fen"], 0)
        self.assertEqual(result["full"]["end_fen"], 205_465_257)
        self.assertIsNone(result["full"]["exit_day"])
        self.assertFalse(result["full"]["qualified"])
        windows = result["trials"]
        self.assertEqual(len(windows), 73)
        self.assertEqual(sum(t["fixed"] for t in windows), 4)
        self.assertEqual(
            [t["key"] for t in windows if t["cash_goal"]],
            ["2019-02", "2019-03", "2019-05", "2019-06"],
        )
        for t in windows:
            self.assertEqual(
                t["qualified"], t["end_fen"] >= 200_000_000 and t["risk"]["within"]
            )
            self.assertEqual(
                t["conservative"],
                t["end_fen"] >= 200_000_000 and t["risk"]["upper_within"],
            )
        reference = z.drop_duplicates("execute").set_index("execute")
        for decision in book["schedule"]:
            prev = reference.loc[decision["date"]]
            for key in ("strong", "breadth", "index_vol"):
                self.assertEqual(decision[key], prev[key])
        allocation = Counter(
            (h["signal"], m.industry(h["signal"])[h["code"]]) for h in book["targets"]
        )
        self.assertLessEqual(max(allocation.values()), 4)
