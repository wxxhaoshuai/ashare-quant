"""The equity anchor, not the January opening, is a return denominator."""

import unittest

from alpha import periods


class AnnualReturns(unittest.TestCase):
    def setUp(self):
        self.row = {
            "first": "2025-01-02",
            "last": "2026-01-05",
            "anchor": "2024-12-31",
            "start_fen": 100,
            "end_fen": 99,
            "net_fen": -1,
            "cost_fen": 3,
            "arm": "price",
            "scenario": "standard",
            "pnl": {
                "by_year": [
                    {
                        "year": "2025",
                        "start_fen": 100,
                        "end_fen": 110,
                        "net_fen": 10,
                        "cost_fen": 1,
                        "price_fen": 10,
                        "dividend_fen": 1,
                    },
                    {
                        "year": "2026",
                        "start_fen": 110,
                        "end_fen": 99,
                        "net_fen": -11,
                        "cost_fen": 2,
                        "price_fen": -9,
                        "dividend_fen": 0,
                    },
                ]
            },
        }
        self.nav = {
            "dates": ["2024-12-31", "2025-01-02", "2025-12-31", "2026-01-05"],
            "arms": {"price": {"standard": [100, 100, 110, 99]}},
        }

    def test_compounding_and_cash_only_first_day(self):
        first, last = periods.annual(self.row, self.nav)
        self.assertEqual(first["first"], "2025-01-02")
        self.assertEqual(first["total"], 0.1)
        self.assertEqual(last["total"], -0.1)
        self.assertEqual(last["start_fen"], 110)
        self.assertAlmostEqual((1 + first["total"]) * (1 + last["total"]), 0.99)

    def test_wrong_anchor_or_inconsistent_flow_rejected(self):
        self.nav["arms"]["price"]["standard"][2] -= 1
        with self.assertRaisesRegex(ValueError, "年度盈亏"):
            periods.annual(self.row, self.nav)
        self.nav["arms"]["price"]["standard"][2] += 1
        self.row["pnl"]["by_year"][0]["price_fen"] += 1
        with self.assertRaisesRegex(ValueError, "年度盈亏"):
            periods.annual(self.row, self.nav)
