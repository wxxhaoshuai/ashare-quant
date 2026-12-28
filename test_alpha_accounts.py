"""Causal panel, independent cash restarts, and exact archival replay."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from alpha import OLD, ROOT
from alpha.accounts import CAPITAL, META, _ledgers, _panel, _windows, evaluate, verify
from growth.trade import TABLES, read_account

SCRATCH = ROOT / "tmp/alpha/accounts"


class Panel(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            [
                [1, 0, "A", "2021-12-24", "2021-12-27", "钢铁", "dev", 0.4, np.nan],
                [2, 0, "A", "2021-12-31", "2022-01-04", "钢铁", "dev", 0.5, 0.0],
                [2, 1, "B", "2021-12-31", "2022-01-04", "银行", "dev", 0.1, 1.0],
                [3, 0, "A", "2025-01-03", "2025-01-06", "钢铁", "recent", 0.7, 0.9],
                [4, 0, "A", "2026-12-11", "", "钢铁", "snapshot", 0.4, np.nan],
            ],
            columns=[*META, "price", "daily_mix"],
        )
        self.arms = {"price": "六期价量", "daily_mix": "日线"}

    def test_dates_by_execution_and_no_labels(self):
        z = self.rows.assign(gain=np.inf, future=-999)
        actual = _panel(z, self.arms, self.rows)
        pd.testing.assert_frame_equal(
            actual, self.rows.iloc[1:4].reset_index(drop=True)
        )
        self.assertEqual(actual.signal.iloc[0], "2021-12-31")
        for k in ("gain", "future", "label", "../price", "t", "bad key"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                _panel(z, {**self.arms, k: "无效"}, self.rows)

    def test_cannot_change_pool_order_clock_or_control(self):
        z = self.rows
        for variant in (
            z.iloc[[0, 2, 1, 3, 4]],
            z.drop(1),
            pd.concat([z, z.iloc[1:2]]),
            z.assign(price=z.price + 1e-12),
            z.assign(industry="未知"),
            z.assign(execute="2024-01-01"),
            z.assign(daily_mix=np.inf),
            z.assign(daily_mix=np.nan),
            z.assign(daily_mix="0"),
        ):
            with self.assertRaises(ValueError):
                _panel(variant, self.arms, self.rows)
        with self.assertRaises(ValueError):
            _panel(z, {"daily_mix": "无基线"}, z)

    def test_disjoint_successes_do_not_count_overlap_twice(self):
        windows = [
            {
                "first": d,
                "last": end,
                "qualified": True,
                "conservative": False,
                "cash_goal": False,
            }
            for d, end in (("2022-01-04", "2023-12-29"), ("2023-01-03", "2024-12-31"))
        ]
        point = _windows(windows)
        self.assertEqual(
            (point["hits"], point["disjoint"], point["disjoint_n"]), (2, 1, 1)
        )
        self.assertEqual(_windows([])["n"], 0)

    def test_row_level_replay_detects_even_a_cent(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=SCRATCH) as tmp:
            ledger = Path(tmp) / "ledger"
            book = {table: [] for table in TABLES}
            book["nav"] = [{"date": "2022-01-04", "equity": CAPITAL}]
            with _ledgers(ledger, False) as record:
                record("full", book, {"days": 1})
            self.assertEqual(read_account(ledger), book)
            book["nav"][0]["equity"] += 1
            with (
                self.assertRaisesRegex(ValueError, "重放明细不符"),
                _ledgers(ledger, True) as check,
            ):
                check("full", book, {"days": 1})


@unittest.skipUnless((OLD / "completed.json").is_file(), "需六期原价量归档及行情")
class Archive(unittest.TestCase):
    def test_frozen_account_cash_restarts_and_verify(self):
        z = pd.read_parquet(OLD / "scores.parquet", columns=[*META, "price"])
        arms = {"price": "原价量"}
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=SCRATCH) as tmp:
            dest = Path(tmp) / "output"
            result = evaluate(z, arms, output=dest)
            self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
            audit = result["audit"]
            self.assertEqual(
                (
                    audit["accounts"],
                    audit["matched_controls"],
                    audit["max_difference_fen"],
                ),
                (45, 42, 0),
            )
            self.assertEqual(
                [a["end_fen"] for a in result["accounts"]],
                [
                    97_109_206,
                    90_199_977,
                    102_277_171,
                    107_885_735,
                    103_585_400,
                    108_164_048,
                ],
            )
            self.assertEqual(len(result["windows"]), 39)
            for row in result["windows"]:
                self.assertEqual(row["sample"], "validation")
                self.assertEqual(row["start_fen"], CAPITAL)
                self.assertEqual(
                    row["qualified"],
                    row["end_fen"] >= 2 * CAPITAL and row["open_dd"] <= 0.25,
                )
            for row in result["accounts"]:
                mode, sample = row["scenario"], row["sample"]
                self.assertEqual(row["n"], 13 if sample == "validation" else 0)
                self.assertEqual(row["vs_price"], 0)
                self.assertIsNone(row["exit_day"])
                self.assertLessEqual(row["drawdown"], row["open_dd"])
                self.assertLessEqual(row["open_dd"], row["upper"])
                self.assertEqual(
                    sum(y["net_fen"] for y in row["pnl"]["by_year"]),
                    row["end_fen"] - CAPITAL,
                )
                curve = result["nav"][sample]
                path = curve["arms"]["price"][mode]
                self.assertEqual(
                    (curve["dates"][0], path[0], path[-1]),
                    (row["anchor"], CAPITAL, row["end_fen"]),
                )
                self.assertEqual(len(curve["dates"]), len(path))
                self.assertEqual(len(path), row["days"] + 1)
                self.assertAlmostEqual(
                    curve["bench"][-1] / CAPITAL - 1, row["bench"], delta=1e-8
                )
            first = read_account(dest / "validation/price/standard")["schedule"][0]
            recent = read_account(dest / "recent/price/standard")["nav"][0]
            self.assertEqual(
                (first["signal"], first["date"]), ("2021-12-31", "2022-01-04")
            )
            self.assertEqual(
                (recent["date"], recent["cash"], recent["positions"]),
                ("2025-01-02", CAPITAL, 0),
            )
            self.assertEqual(verify(z.assign(gain=np.inf), arms, output=dest), result)
            path = dest / "validation/price/standard/orders.parquet"
            with path.open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "指纹变化"):
                evaluate(z, arms, output=dest)
