"""Boundary tests and independent SQL checks for the as-of fundamental features."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import flow.fundamentals as ft

COLUMNS = [
    "fin_period",
    "fin_known",
    "fin_lag",
    "profit_delta",
    "revenue_growth",
    "margin_delta",
]
UNIT = 10_000_000_000  # fen per 100 million yuan


def actual(period, published, profit, revenue, *, code="600000", known=None):
    return (
        code,
        "actual",
        period,
        published,
        known or published,
        profit,
        profit,
        revenue,
    )


def inputs(*dates):
    return pd.DataFrame({"code": ["sh.600000"] * len(dates), "signal": list(dates)})


class AsOfChecks(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parent / "tmp" / "flow_fund"
        folder.mkdir(exist_ok=True, parents=True)
        location = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(location.cleanup)
        self.path = Path(location.name) / "sample.sqlite"
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE financial(
                code TEXT,kind TEXT,period TEXT,date TEXT,known_day TEXT,
                low INTEGER,high INTEGER,revenue INTEGER)""")

    def insert(self, *reports):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany("INSERT INTO financial VALUES(?,?,?,?,?,?,?,?)", reports)

    def test_nonchronological_inputs_late_prior_and_strict_cutoff(self):
        self.insert(
            actual(
                "2023-03-31", "2023-04-13", -UNIT // 5, 4 * UNIT, known="2024-05-03"
            ),
            actual("2024-03-31", "2024-04-20", UNIT // 2, 5 * UNIT, known="2024-05-01"),
            actual("2023-12-31", "2024-04-19", UNIT, 2 * UNIT, known="2024-05-05"),
            actual("2024-03-31", "2024-04-18", UNIT, UNIT, code="000001"),
            ("600000", "forecast", "2024-06-30", "2024-03-01", "2024-03-01", 0, 1, 5),
            ("600000", "flash", "2024-03-31", "2024-04-10", "2024-04-10", 1, 1, 1),
            ("600000", "actual", "2024-06-30", "2024-07-10", None, 1, 1, 1),
        )
        rows = inputs(
            "2024-05-06", "2024-05-01", "2024-05-03", "2024-05-04", "2024-08-03"
        )
        rows.index = pd.Index([9, 5, 9, 8, 8], name="id")
        rows["label"] = np.arange(len(rows))
        x = rows.copy()
        before = self.path.read_bytes()
        result = ft.fundamentals(rows, self.path)
        self.assertEqual(list(result.columns), COLUMNS)
        pd.testing.assert_frame_equal(rows, x)
        self.assertTrue(result.index.identical(rows.index))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(
            result.fin_period.tolist(),
            ["2024-03-31", "", "2024-03-31", "2024-03-31", "2024-03-31"],
        )
        self.assertEqual(
            result.fin_known.tolist(),
            ["2024-05-03", "", "2024-05-01", "2024-05-03", "2024-05-03"],
        )
        self.assertTrue(result.iloc[1, 2:].isna().all())
        self.assertEqual(result.fin_lag.iloc[2], 33)
        self.assertTrue(result.iloc[2, 3:].isna().all())
        for i in (0, 3, 4):
            np.testing.assert_allclose(
                result.iloc[i, 3:].to_numpy(float), [0.7, 0.25, 0.15]
            )
        pd.testing.assert_frame_equal(
            result.iloc[1:3], ft.fundamentals(rows.iloc[1:3], self.path)
        )

    def test_age_cap_and_no_substitution_for_missing_year(self):
        self.insert(
            actual("2021-12-31", "2022-04-01", UNIT, UNIT),
            actual("2022-09-30", "2022-10-10", UNIT, UNIT),
            actual("2023-12-31", "2024-02-01", UNIT, UNIT),
        )
        x = ft.fundamentals(inputs("2024-12-30", "2024-12-31"), self.path)
        self.assertEqual(x.fin_period.tolist(), ["2023-12-31", ""])
        self.assertEqual(x.fin_known.tolist(), ["2024-02-01", ""])
        self.assertEqual(x.fin_lag.iloc[0], 365)
        self.assertTrue(np.isnan(x.fin_lag.iloc[1]))
        self.assertTrue(x.iloc[:, 3:].isna().all().all())

    def test_denominators_and_partial_amounts(self):
        cases = [
            (-2 * UNIT, 0, -UNIT, UNIT, [0.5, np.nan, np.nan]),
            (0, UNIT, UNIT, -UNIT, [1.0, -2.0, np.nan]),
            (UNIT, UNIT, 0, None, [-1.0, np.nan, np.nan]),
            (UNIT, UNIT, None, 2 * UNIT, [np.nan, 1.0, np.nan]),
            (UNIT, -UNIT, 2 * UNIT, 2 * UNIT, [1.0, np.nan, np.nan]),
        ]
        rows = inputs(*["2025-05-01"] * len(cases))
        for i, (p, r, q, s, _) in enumerate(cases):
            code = str(600000 + i)
            rows.loc[i, "code"] = "sh." + code
            self.insert(
                actual("2024-03-31", "2024-04-01", p, r, code=code),
                actual("2025-03-31", "2025-04-29", q, s, code=code),
            )
        x = ft.fundamentals(rows, self.path)
        np.testing.assert_allclose(
            x.iloc[:, 3:].to_numpy(), [case[-1] for case in cases], equal_nan=True
        )

    def test_malformed_or_duplicate_records_fail_closed(self):
        report = actual("2024-03-31", "2024-04-25", UNIT, UNIT)
        rows = inputs("2024-06-01")
        for i, bad in [
            (2, "2024-03-28"),
            (2, "2023-02-29"),
            (3, "2024-03-30"),
            (3, "2024-04-26"),
            (4, "2024-04-24"),
            (4, "2024-04-31"),
            (6, UNIT + 1),
            (7, 1.5),
        ]:
            with self.subTest(column=i, value=bad):
                copy = list(report)
                copy[i] = bad
                self.insert(copy)
                with self.assertRaises(ValueError):
                    ft.fundamentals(rows, self.path)
                with closing(sqlite3.connect(self.path)) as db, db:
                    db.execute("DELETE FROM financial")
        self.insert(report, report)
        with self.assertRaisesRegex(ValueError, "重复"):
            ft.fundamentals(rows, self.path)

    def test_empty_unknown_invalid_and_read_only(self):
        empty = ft.fundamentals(inputs(), self.path)
        self.assertEqual(empty.shape, (0, 6))
        self.assertEqual(list(empty), COLUMNS)
        missing = ft.fundamentals(inputs("2025-02-01"), self.path)
        self.assertEqual(missing.fin_period.tolist(), [""])
        self.assertTrue(missing.iloc[:, 2:].isna().all().all())
        for invalid in [
            inputs("2025-02-29"),
            inputs("20250202"),
            inputs(None),
            inputs("2025-02-01").assign(code="sz.600000"),
            pd.DataFrame(),
        ]:
            with self.assertRaises(ValueError):
                ft.fundamentals(invalid, self.path)
        path = self.path.with_name("absent.sqlite")
        with self.assertRaises(sqlite3.OperationalError):
            ft.fundamentals(inputs("2024-03-31"), path)
        self.assertFalse(path.exists())

    @unittest.skipUnless(ft.SAVED_RECORD.is_file(), "需要已冻结的快照指纹")
    def test_wrong_fingerprints_do_not_fall_back_to_live_database(self):
        for key in ["SAVED_RECORD", "SAVED_DB"]:
            with (
                patch.object(ft, key, self.path),
                self.assertRaisesRegex(ValueError, "指纹"),
            ):
                ft.fundamentals(inputs("2024-03-31"))


@unittest.skipUnless(ft.SAVED_DB.is_file(), "需要已冻结的正式业绩快照")
class FrozenFeedChecks(unittest.TestCase):
    def test_independent_period_max_and_annual_pairing(self):
        source = {}
        with closing(
            sqlite3.connect(ft.SAVED_DB.as_uri() + "?mode=ro", uri=True)
        ) as db:
            for code, period, known, profit, revenue in db.execute(
                """SELECT code,period,known_day,low,revenue FROM financial
                   WHERE kind='actual' AND known_day IS NOT NULL"""
            ):
                source.setdefault(code, {})[period] = (known, profit, revenue)
        codes = sorted(set(sorted(source)[::13]) | {"600000", "600926"})
        signals = [
            "2015-12-04",
            "2019-05-10",
            "2023-06-16",
            "2025-12-05",
            "2026-04-30",
            "2026-05-01",
            "2026-09-04",
            "2026-12-04",
        ]
        keys = [(c, s) for c in codes for s in signals]
        rows = pd.DataFrame(
            {
                "code": [("sh." if c[0] == "6" else "sz.") + c for c, _ in keys],
                "signal": [s for _, s in keys],
            }
        )
        output = ft.fundamentals(rows)
        count = 0
        for (code, signal), result in zip(
            keys, output.itertuples(index=False), strict=True
        ):
            floor = (date.fromisoformat(signal) - timedelta(days=365)).isoformat()
            issued = {k: v for k, v in source[code].items() if v[0] < signal}
            newest = max((p for p in issued if p >= floor), default="")
            self.assertEqual(result.fin_period, newest)
            if not newest:
                self.assertEqual(result.fin_known, "")
                self.assertTrue(np.isnan(result[2:]).all())
                continue
            count += 1
            current = issued[newest]
            prior = issued.get(str(int(newest[:4]) - 1) + newest[4:])
            self.assertEqual(
                result.fin_lag,
                (date.fromisoformat(signal) - date.fromisoformat(newest)).days,
            )
            if not prior:
                self.assertEqual(result.fin_known, current[0])
                self.assertTrue(np.isnan(result[3:]).all())
                continue
            self.assertEqual(result.fin_known, max(prior[0], current[0]))
            self.assertLess(result.fin_known, signal)
            self.assertAlmostEqual(
                result.profit_delta, (current[1] - prior[1]) / max(abs(prior[1]), UNIT)
            )
            self.assertAlmostEqual(result.revenue_growth, current[2] / prior[2] - 1)
            self.assertAlmostEqual(
                result.margin_delta, current[1] / current[2] - prior[1] / prior[2]
            )
        self.assertGreater(count, 100)
        self.assertLess(count, len(keys) - 100)
