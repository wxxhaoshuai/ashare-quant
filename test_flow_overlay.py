"""Original 100-week grades with deterministic synthetic financing labels for the adapter."""

import unittest
from collections import Counter
from copy import deepcopy

import pandas as pd

from features import Market
from flow import OUT
from flow.archive import SCENARIOS
from flow.overlay import (
    COLUMNS,
    MODELS,
    POOLS,
    _check_positions,
    _pool,
    _validated,
    run,
)
from growth.design import load


@unittest.skipUnless((OUT / "completed.json").is_file(), "需要六期近期原始账户")
class FinancingOverlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market("all")
        cls.original = cls.m.universe
        source = pd.read_parquet(
            OUT / "scores.parquet",
            columns=COLUMNS,
            filters=[("sample", "in", ["recent", "snapshot"])],
        )
        source["financing"] = ((source.j + source.t) % 4 - 1).astype("int8")
        cls.sample = source[source.execute.ne("")].reset_index(drop=True)
        cls.results, cls.books = run(cls.m, source.sample(frac=1, random_state=42))

    def test_controls_match_six_archived_ledgers_without_snapshot(self):
        self.assertIs(self.original, self.m.universe)
        self.assertEqual(set(self.results), set(MODELS))
        self.assertEqual(set(self.books), set(MODELS))
        for key in MODELS:
            self.assertEqual(set(self.results[key]), set(POOLS))
            for mode in SCENARIOS:
                folder = OUT / "ledgers/recent" / key / mode
                self.assertEqual(
                    self.results[key]["full"][mode], load(folder / "summary.json")
                )
                for table, values in self.books[key]["full"][mode].items():
                    pd.testing.assert_frame_equal(
                        pd.DataFrame(values),
                        pd.read_parquet(folder / (table + ".parquet")),
                        check_exact=True,
                    )
                for group in POOLS:
                    row = self.results[key][group][mode]
                    self.assertEqual(row["trials"], [])
                    self.assertEqual(row["audit"]["max_difference_fen"], 0)
                    self.assertEqual(row["full"]["start_fen"], 100_000_000)
                    self.assertEqual(row["full"]["first"], "2025-01-02")
                    self.assertEqual(row["full"]["last"], "2026-12-11")
                    self.assertEqual(row["full"]["weeks"], 100)
                    self.assertEqual(len(self.books[key][group][mode]["targets"]), 2000)

    def test_pool_membership_applies_to_retention_and_every_buy_request(self):
        by_key = self.sample.set_index(["signal", "code"])
        financing = by_key.financing.to_dict()
        sector = by_key.industry.to_dict()
        for key in MODELS:
            for group, allowed in (("complete", {-1, 0, 1}), ("high", {1})):
                eligible = self.sample[self.sample.financing.isin(allowed)]
                sizes = eligible.groupby("execute").size().to_dict()
                for mode in SCENARIOS:
                    book = self.books[key][group][mode]
                    self.assertEqual(
                        {w["date"]: w["eligible"] for w in book["schedule"]}, sizes
                    )
                    positions = book["targets"]
                    self.assertTrue(
                        all(
                            financing[r["signal"], r["code"]] in allowed
                            for r in positions
                        )
                    )
                    counts = Counter(
                        (r["signal"], sector[r["signal"], r["code"]]) for r in positions
                    )
                    self.assertLessEqual(max(counts.values()), 4)
                    self.assertTrue(
                        all(
                            financing[o["signal"], o["code"]] in allowed
                            for o in book["orders"]
                            if o["requested"] > 0
                        )
                    )
                    # Previous holdings losing eligibility still require an exit attempt.
                    self.assertTrue(
                        any(
                            financing.get((o["signal"], o["code"])) not in allowed
                            for o in book["orders"]
                            if o["requested"] < 0
                        )
                    )

    def test_rejects_stale_scores_partial_or_duplicate_weeks_and_invalid_financing(
        self,
    ):
        shifted = self.sample.copy()
        shifted.loc[0, "price"] += 1e-9
        for case in [
            shifted,
            self.sample.iloc[1:],
            self.sample.assign(financing=3),
            self.sample.assign(financing=True),
            self.sample.assign(financing=float("nan")),
            pd.concat([self.sample, self.sample.iloc[:1]]),
        ]:
            with self.assertRaises(ValueError):
                _validated(self.m, case)

    def test_inadequate_baskets_never_relax_to_full(self):
        first = self.sample.signal.iloc[0]
        for mode in ("high", "complete"):
            with self.subTest(mode=mode):
                data = self.sample.copy()
                data.loc[data.signal.eq(first), "financing"] = 2
                with self.assertRaisesRegex(ValueError, mode + " " + first):
                    _pool(self.m, data, mode)
        # Over 20 names in just two industries cannot pass the four-per-industry limit.
        data = self.sample.copy()
        subset = data.loc[data.signal.eq(first)]
        industries = subset.industry.value_counts().index[:2]
        self.assertGreater(len(subset[subset.industry.isin(industries)]), 20)
        data.loc[subset.index, "financing"] = subset.industry.isin(industries).astype(
            "int8"
        )
        with self.assertRaisesRegex(ValueError, "最多 8 只"):
            _pool(self.m, data, "high")

    def test_audit_catches_extra_cost_and_tampered_retained_position(self):
        base = self.books["price"]["full"]["prefunded"]
        for field in ("orders", "targets"):
            with self.subTest(field=field):
                book = {**base, field: deepcopy(base[field])}
                if field == "orders":
                    item = next(o for o in book[field] if not o["filled"])
                    item["commission"] = 1
                else:
                    item = next(r for r in book[field] if r["existing"] > 0)
                    item["existing"] += 1
                with self.assertRaises(ValueError):
                    _check_positions(self.m, self.sample, "price", book)
