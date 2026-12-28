"""Checks for cash, settlement, attributed net contribution and archive verification."""

import json
import unittest
from decimal import Decimal

import pandas as pd

from flow import OUT
from flow.pnl import TABLES, _rebuild, attribute
from growth.design import load
from ingest import ROOT
from ledger import Action, Bar, Ledger, Order
from reserved import convert


def synthetic(old="sh.600837"):
    ledger = Ledger(load(ROOT / "experiment.json"))
    ledger.day = "2024-12-27"
    ledger.begin("2024-12-30")
    ledger.trade(
        Order("2024-12-27", ledger.day, old, 100, 2_000_000),
        Bar(1000, 1000, True, False),
    )
    ledger.close({old: 1000})
    return ledger


def frames(ledger):
    return [
        pd.DataFrame(data)
        for data in (ledger.nav, ledger.positions, ledger.orders, ledger.flows)
    ]


def compute(items):
    return _rebuild(*items, start=100_000_000, multiple=1)[0]


class CashFlowTests(unittest.TestCase):
    def test_cross_year_dividend_after_exit_and_no_second_credit(self):
        code = "sh.600000"
        b = synthetic(code)
        event = Action(
            code,
            b.day,
            "2024-12-31",
            "2025-01-02",
            "",
            Decimal("0.50"),
            Decimal(0),
            Decimal(0),
        )
        b.begin(event.ex, [event])
        b.trade(
            Order("2024-12-30", b.day, code, -100, 2_000_000),
            Bar(950, 950, True, False),
        )
        b.close({})
        pending = compute(frames(b))
        b.begin(event.pay)
        b.close({})
        after = compute(frames(b))
        self.assertEqual(b.nav[-2]["receivable"], 4000)
        self.assertEqual(after["price_fen"], -5000)
        self.assertEqual(after["dividend_fen"], 4000)
        self.assertEqual(after["cost_fen"], 551 + 597)
        self.assertEqual(after["net_fen"], pending["net_fen"])
        self.assertEqual(after["by_year"][1]["net_fen"], 0)
        self.assertEqual(after["top"], [{"code": code, "net_fen": after["net_fen"]}])

    def test_open_bonus_shares_valued_once(self):
        b = synthetic()
        code = "sh.600837"
        e = Action(
            code,
            b.day,
            "2024-12-31",
            "",
            "2025-01-02",
            Decimal(0),
            Decimal(0),
            Decimal("0.25"),
        )
        b.begin(e.ex, [e])
        b.close({code: 800})
        result = compute(frames(b))
        self.assertEqual(result["price_fen"], 0)
        self.assertEqual(result["net_fen"], -551)

    def test_conversion_counted_as_one_economic_position(self):
        b = synthetic()
        first = load(ROOT / "conversions.json")[0]
        b.begin(first["effective"])
        convert(b, first)
        b.close({first["new"]: 1650})
        rows = frames(b)
        result = compute(rows)
        self.assertEqual(result["price_fen"], 62 * 1650 - 100 * 1000)
        self.assertEqual(result["top"], [{"code": first["new"], "net_fen": 1749}])
        rows[-1].loc[1, "delta"] += 1
        with self.assertRaisesRegex(ValueError, "换股"):
            compute(rows)

    def test_midperiod_corruption_not_hidden_by_final_nav(self):
        b = synthetic()
        b.begin("2024-12-31")
        b.close({"sh.600837": 1000})
        for i, column in (
            (0, "cash"),
            (0, "market"),
            (1, "shares"),
            (1, "value"),
            (2, "commission"),
        ):
            with self.subTest(column=column), self.assertRaises(ValueError):
                rows = frames(b)
                rows[i].loc[0, column] += 1
                compute(rows)


@unittest.skipUnless(
    (OUT / "residual/complete.json").is_file(), "需完整六期主研究和追加账本"
)
class FrozenAttributions(unittest.TestCase):
    def test_all_continuous_books(self):
        all_results = {}
        for root in [OUT, OUT / "residual"]:
            summaries = load(root / "books.json")
            for path in sorted((root / "ledgers").glob("*/*/*/nav.parquet")):
                where = path.parent
                sample, arm, mode = where.relative_to(root / "ledgers").parts
                with self.subTest(account=str(where)):
                    self.assertTrue(
                        all((where / (name + ".parquet")).is_file() for name in TABLES)
                    )
                    x = attribute(where)
                    ref = summaries[sample][arm][mode]["full"]
                    self.assertEqual(x["net_fen"], ref["end_fen"] - ref["start_fen"])
                    self.assertEqual(x["cost_fen"], sum(ref["costs"].values()))
                    self.assertEqual(
                        x["dividend_fen"],
                        ref["gross_dividends"] - ref["dividend_reserve"],
                    )
                    self.assertEqual(
                        x["net_fen"], sum(y["net_fen"] for y in x["by_year"])
                    )
                    self.assertEqual(x["max_difference_fen"], 0)
                    self.assertEqual(len(x["top"]), 5)
                    self.assertEqual(len(x["bottom"]), 5)
                    self.assertEqual(json.loads(json.dumps(x, allow_nan=False)), x)
                    all_results[sample, arm, mode] = x
        self.assertEqual(len(all_results), 54)
        self.assertEqual(sum(x["days"] for x in all_results.values()), 65_178)
        self.assertEqual(
            all_results["recent", "combined", "standard"]["price_fen"], -12_972_511
        )
        self.assertEqual(
            all_results["recent", "residual", "standard"]["top"][0],
            {"code": "sh.601868", "net_fen": 3_319_069},
        )
