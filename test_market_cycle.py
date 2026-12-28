"""The cycle observer is a read-only report with no simulator access."""

import csv
import io
import json
import shutil
import unittest
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from forward.clock_cn import parse
from market_cycle import CODES, DATA
from market_cycle.model import after_two, scan, turn_line
from market_cycle.report import table
from market_cycle.source import collect, decode, latest, load, sessions

FRIDAY = "2026-12-25"
SUNDAY = parse("2026-12-27T22:00:00+08:00")


class CycleBoundary(unittest.TestCase):
    def test_calendar_months(self):
        for d, expected in (
            ("2026-11-25", "2027-01-25"),
            ("2026-12-31", "2027-02-28"),
            ("2023-12-31", "2024-02-29"),
            ("2024-07-31", "2024-09-30"),
            ("2025-10-31", "2025-12-31"),
        ):
            self.assertEqual(str(after_two(date.fromisoformat(d))), expected)

    def test_ticks(self):
        self.assertEqual(turn_line("bear", 389824), 467789)
        self.assertEqual(turn_line("bull", 505966), 404772)
        for base in range(20000, 20200):
            high = turn_line("bear", base)
            low = turn_line("bull", base)
            self.assertTrue((high - 1) * 5 < base * 6 <= high * 5)
            self.assertTrue(low * 5 <= 4 * base < (low + 1) * 5)

    def test_require_time_and_close_on_same_day(self):
        days = [
            "2026-01-02",
            "2026-02-27",
            "2026-03-02",
            "2026-03-03",
            "2026-03-04",
            "2026-05-03",
        ]
        values = [10000, 7999, 8001, 8000, 9700, 9600]
        values_by_day = scan(days, values)
        self.assertEqual(
            [r["state"] for r in values_by_day],
            ["waiting"] * 3 + ["bear", "bear", "bull"],
        )
        self.assertEqual(values_by_day[-1]["anchor"], "2026-03-03")
        self.assertTrue(values_by_day[4]["level_ok"])
        self.assertFalse(values_by_day[4]["time_ok"])

    def test_keep_earliest_when_tied(self):
        ds = [
            "2026-01-10",
            "2026-01-30",
            "2026-03-10",
            "2026-03-11",
            "2026-03-15",
            "2026-05-11",
        ]
        xs = scan(ds, [100, 100, 80, 70, 70, 84])
        self.assertEqual(xs[2]["anchor"], ds[0])
        self.assertEqual(xs[4]["pivot"], ds[3])
        self.assertEqual(xs[-1]["state"], "bull")

    def test_confirmation_does_not_backfill(self):
        ds = ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-30", "2026-05-01"]
        vals = [100, 60, 80, 96, 95]
        result = scan(ds, vals)
        self.assertEqual(result[1]["state"], "waiting")
        self.assertEqual(result[-1]["state"], "bear")
        self.assertEqual(result[-1]["pivot"], ds[2])
        for i in range(1, len(vals) + 1):
            self.assertEqual(scan(ds[:i], vals[:i]), result[:i])

    def test_new_low_restarts_clock(self):
        ds = ["2026-01-01", "2026-03-01", "2026-04-29", "2026-05-01", "2026-06-29"]
        out = scan(ds, [100, 80, 70, 90, 84])
        self.assertEqual(out[-2]["state"], "bear")
        self.assertEqual(out[-2]["mature"], ds[-1])
        self.assertEqual(out[-1]["state"], "bull")

    def test_neutral_overlapping_thresholds(self):
        ds = ["2026-01-01", "2026-01-03", "2026-03-03"]
        self.assertEqual(scan(ds, [100, 50, 65])[-1]["state"], "bull")
        self.assertEqual(scan(ds, [50, 100, 65])[-1]["state"], "bear")

    def test_short_history_and_windows(self):
        ds = [str(date(2024, 1, 1) + timedelta(days=j)) for j in range(201)]
        series = [10000, *[8000 + i for i in range(200)]]
        out = scan(ds, series)
        self.assertIsNone(out[19]["r20"])
        self.assertIsNone(out[58]["dd60"])
        self.assertIsNone(out[198]["ma200"])
        self.assertEqual(out[-1]["ma200"], sum(series[1:]) / 200)
        self.assertEqual(out[59]["high60"], 10000)
        self.assertEqual(out[60]["high60"], series[60])

    def test_invalid_sequence(self):
        ds = ["2026-01-01", "2026-01-02"]
        for days, prices in (
            ([], []),
            (ds, [10]),
            (ds[::-1], [1, 1]),
            (ds[:1] * 2, [1, 2]),
            (ds, [1, -1]),
            (ds, [1, 0]),
            (ds, [1, True]),
            (ds, [1, 1.0]),
        ):
            with self.assertRaises(ValueError):
                scan(days, prices)


class CycleSource(unittest.TestCase):
    def test_session_boundary(self):
        self.assertEqual(latest(SUNDAY), FRIDAY)
        self.assertEqual(latest(parse("2026-12-28T06:59:59+00:00")), FRIDAY)
        self.assertEqual(latest(parse("2026-12-28T07:00:00+00:00")), "2026-12-28")
        self.assertEqual(latest(parse("2027-01-01T15:00:00+08:00")), "2026-12-31")
        with self.assertRaises(ValueError):
            latest(parse("2028-01-01T16:00:00+08:00"))

    def test_prices(self):
        def packed(**extra):
            a = {
                "indexCode": "000300",
                "tradeDate": "20240102",
                "indexNameCn": "沪深300",
                "open": 12,
                "high": 12,
                "low": 10,
                "close": 11.01,
            }
            b = {**a, "tradeDate": "20240103", "change": -1.00, "close": 10, **extra}
            return json.dumps({"data": [a, b], "success": True, "code": "200"})

        def run(body):
            return decode(body, "000300", ["2024-01-02", "2024-01-03"])

        self.assertEqual(run(packed()), [1101, 1000])
        for msg in (
            "[]",
            "null",
            '{"code":200}',
            packed(indexNameCn=None),
            packed(indexCode="000852"),
            packed(tradeDate="20240102"),
            packed(high=9),
            packed(change=-0.99),
            packed(close=0),
            packed(close=11.001),
            packed(low=False),
        ):
            with self.assertRaises(ValueError):
                run(msg)

    def test_soft_failure_no_archive_until_complete(self):
        days = ["2024-01-02"]

        def mock(c, d):
            if c == "000905":
                return b"[]"
            return json.dumps(
                {
                    "data": [
                        {
                            "indexCode": c,
                            "tradeDate": "20240102",
                            "indexNameCn": CODES[c],
                            "open": 1,
                            "high": 1,
                            "low": 1,
                            "close": 1,
                        }
                    ],
                    "code": 200,
                    "success": True,
                }
            ).encode()

        with (
            TemporaryDirectory() as tmp,
            patch("market_cycle.source.sessions", return_value=days),
            patch("market_cycle.source.time.sleep"),
        ):
            root = Path(tmp)
            with self.assertRaises(ValueError):
                collect(FRIDAY, clock=lambda: SUNDAY, root=root, getter=mock)
            self.assertFalse((root / FRIDAY / "complete.json").exists())

    def test_cross_day_abort(self):
        clock = iter([SUNDAY, SUNDAY, parse("2026-12-28T15:00:01+08:00")])
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "日期变化"):
                collect(
                    FRIDAY,
                    clock=lambda: next(clock),
                    root=Path(tmp),
                    getter=lambda *_: b"[]",
                )
            self.assertEqual(list(Path(tmp).iterdir()), [])


@unittest.skipUnless((DATA / FRIDAY / "complete.json").is_file(), "缺少周五原始档案")
class ArchivedCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.days, cls.raw = load(FRIDAY, clock=lambda: SUNDAY)
        cls.records = {c: scan(cls.days, series) for c, series in cls.raw.items()}

    def test_observed(self):
        self.assertEqual(len(self.days), 723)
        self.assertEqual(sessions("2026-12-28"), self.days + ["2026-12-28"])
        self.assertEqual(
            sessions("2027-01-04")[-3:], ["2026-12-30", "2026-12-31", "2027-01-04"]
        )
        for c, peak, close, confirm in (
            ("000300", 505966, 390284, "2026-10-22"),
            ("000985", 668687, 481730, "2026-10-15"),
            ("000905", 903138, 631777, "2026-10-12"),
            ("000852", 895545, 593048, "2026-07-20"),
        ):
            row = self.records[c][-1]
            self.assertEqual(
                (row["state"], row["base"], row["close"], row["confirm"]),
                ("bear", peak, close, confirm),
            )
            self.assertEqual(self.raw[c][self.days.index(row["anchor"])], peak)
            self.assertEqual(
                row["extreme"], min(self.raw[c][self.days.index(confirm) :])
            )
        csi = self.records["000300"]
        self.assertEqual(csi[-1]["high60"], 435762)
        self.assertEqual(csi[-1]["boundary"], 467789)
        self.assertEqual(csi[-1]["ma200"], 451301.03)
        self.assertEqual(csi[self.days.index("2026-10-23")]["state"], "bear")

    def test_start_sensitivity_and_future_truncation(self):
        for c, series in self.raw.items():
            full = self.records[c]
            for n in (244, 400, 500):
                self.assertEqual(scan(self.days[-n:], series[-n:])[-1], full[-1])
            for i, r in enumerate(full):
                if r["day"] == r["confirm"]:
                    self.assertEqual(scan(self.days[:i], series[:i]), full[:i])

    def test_archive_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copytree(DATA / FRIDAY, path / FRIDAY)
            with self.assertRaisesRegex(ValueError, "时间"):
                load(
                    FRIDAY, clock=lambda: parse("2026-12-25T16:00:00+08:00"), root=path
                )
            (path / FRIDAY / "000300.json").write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "不一致"):
                load(FRIDAY, clock=lambda: SUNDAY, root=path)

    def test_csv_precision(self):
        rows = list(
            csv.DictReader(
                io.StringIO(
                    table({"records": self.records, "days": self.days}).decode(
                        "utf-8-sig"
                    )
                )
            )
        )
        self.assertEqual(len(rows), 4 * len(self.days))
        self.assertEqual(
            next(
                q["200日均线"]
                for q in rows
                if q["交易日"] == "2025-01-15" and q["指数"] == "沪深300"
            ),
            "3635.99500",
        )
        for j, q in enumerate(rows):
            if j // 4 >= 199:
                series = self.raw[list(CODES)[j % 4]]
                self.assertEqual(
                    Decimal(q["200日均线"]),
                    Decimal(sum(series[j // 4 - 199 : j // 4 + 1])) / 20000,
                )
