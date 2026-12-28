"""Independent SQL roll-forward on a small held-dividend and fee example."""

import unittest

import duckdb
import pandas as pd

from alpha import ledger_check


class CheckSavedBooks(unittest.TestCase):
    def setUp(self):
        self.db = duckdb.connect(config={"threads": 1})
        self.addCleanup(self.db.close)
        for name, cols, rows in [
            (
                "nav",
                "date cash receivable market equity positions",
                [
                    ("2022-01-04", 89_999_000, 0, 12_000_000, 101_999_000, 1),
                    ("2022-01-05", 89_999_000, 8000, 5_000_000, 95_007_000, 1),
                ],
            ),
            (
                "holdings",
                "date code shares price value",
                [
                    ("2022-01-04", "x", 10000, 1200, 12_000_000),
                    ("2022-01-05", "x", 10000, 500, 5_000_000),
                ],
            ),
            (
                "orders",
                "signal date code filled price commission stamp transfer impact cash",
                [
                    (
                        "2021-12-31",
                        "2022-01-04",
                        "x",
                        10000,
                        1000,
                        700,
                        0,
                        100,
                        200,
                        89_999_000,
                    ),
                ],
            ),
            ("distributions", "date gross reserve", [("2022-01-05", 10000, 2000)]),
            (
                "bars",
                "code date open high low close",
                [
                    ("x", "2022-01-04", 1000, 4000, 900, 1200),
                    ("x", "2022-01-05", 600, 700, 100, 500),
                ],
            ),
        ]:
            table = pd.DataFrame(rows, columns=cols.split())
            if name != "bars":
                table = table.assign(arm="a", scenario="standard", trial="full")
            self.db.register("input", table)
            self.db.execute(f"create table {name} as select * from input")
            self.db.unregister("input")

    def result(self):
        res = self.db.execute(ledger_check.SQL)
        keys = [key[0] for key in res.description]
        return dict(zip(keys, res.fetchone(), strict=True))

    def reference(self):
        return {
            "start_fen": 100_000_000,
            "net_fen": -4_993_000,
            "first": "2022-01-04",
            "last": "2022-01-05",
            "days": 2,
            "end_fen": 95_007_000,
            "cost_fen": 1000,
            "gross_dividends": 10000,
            "dividend_reserve": 2000,
            "orders": 1,
            "fills": 1,
            "open_within": True,
            "upper_within": False,
            "drawdown": 6_992_000 / 101_999_000,
            "open_dd": 6_992_000 / 101_999_000,
            "upper": 38_992_000 / 129_999_000,
            "total": -0.04993,
        }

    def test_unsettled_dividend_and_upper_bound(self):
        self.assertEqual(ledger_check.match(self.result(), self.reference()), 0)

    def test_one_fen_error_cannot_be_hidden(self):
        self.db.execute("update nav set receivable=receivable-1 where receivable>0")
        actual = self.result()
        self.assertEqual(actual["difference"], 1)
        with self.assertRaisesRegex(ValueError, "资金差异"):
            ledger_check.match(actual, self.reference())

    def test_stale_price_or_risk_rejected(self):
        self.db.execute("update bars set open=open+1 where date='2022-01-04'")
        with self.assertRaisesRegex(ValueError, "错价"):
            ledger_check.match(self.result(), self.reference())
        self.db.execute(
            "update bars set open=open-1, high=3400 where date='2022-01-04'"
        )
        with self.assertRaisesRegex(ValueError, "回撤"):
            ledger_check.match(self.result(), self.reference())

    def test_same_day_open_can_be_worse_than_closes(self):
        self.db.execute("update bars set open=200 where date='2022-01-05'")
        record = self.result()
        self.assertEqual(record["open_dd"], 9_992_000 / 101_999_000)
        self.assertGreater(record["open_dd"], record["drawdown"])
