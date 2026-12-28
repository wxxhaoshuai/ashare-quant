"""Synthetic unit cases for the sample gate."""
from datetime import date
import unittest
from unittest.mock import Mock, patch
from probe import adjustment, bars, members, sessions


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"code": f"sh.{i:06}", "updateDate": "2021-06-07"} for i in range(300)]
        self.bar = dict(code="sh.600000", date="2019-01-02", open="10", high="11", low="9",
                        close="10", volume="100", amount="1000", adjustflag="3", isST="0", tradestatus="1")

    def test_membership(self):
        self.assertEqual(len(members(self.rows, "2021-06-11")[0]), 300)

    def test_future_snapshot(self):
        with self.assertRaises(ValueError):
            members(self.rows, "2021-06-06")

    def test_duplicate_member(self):
        with self.assertRaises(ValueError):
            members([self.rows[0]] + self.rows[:-1], "2021-06-11")

    def test_stale_unchanged_universe(self):
        with patch("probe.read", return_value=self.rows):
            self.assertFalse(adjustment(Mock())["ok"])

    def test_ohlc(self):
        self.assertTrue(bars([self.bar], [self.bar["date"]], self.bar["code"])["ok"])

    def test_bad_bar(self):
        for key, value in (("volume", "nan"), ("close", "12"), ("adjustflag", "2"), ("tradestatus", "")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bars([dict(self.bar, **{key: value})], [self.bar["date"]], self.bar["code"])

    def test_missing_day(self):
        with self.assertRaises(ValueError):
            bars([self.bar], ["2019-01-02","2019-01-03"], self.bar["code"])

    def test_partial_calendar(self):
        with self.assertRaises(ValueError):
            sessions([dict(calendar_date="2026-11-27", is_trading_day="1")],
                     date(2026,11,26), date(2026,11,27))


if __name__ == "__main__":
    unittest.main()
