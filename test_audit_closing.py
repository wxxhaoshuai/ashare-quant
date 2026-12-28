"""Tests for the archived after-hours diagnosis. All prices here are offline fixtures."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import audit_closing as audit
from forward import quotes
from test_forward_quotes import _row


class ReferenceCheck(TestCase):
    c = "sz.000001"

    def setUp(self):
        self.end = audit.CLOSE + timedelta(minutes=9)
        self.tx = _row(
            self.c, "tencent", {9: "12.06", 19: "12.06", 20: "0", 30: "20261228150700"}
        )
        self.sin = _row(self.c, "sina", {6: "12.06", 30: audit.SESSION, 31: "15:07:00"})
        self.refs = {self.c: 1206}

    def get(self, raw, src):
        return audit.inspect_batch(raw, [self.c], src, self.end, self.refs)

    def test_daily_totals_do_not_relax_order_checks(self):
        a, ra = self.get(self.tx, "tencent")
        b, rb = self.get(self.sin, "sina")
        self.assertIn("锁定", ra[self.c])
        self.assertIn("核对异常", rb[self.c])
        audit.paired(a, b)
        self.assertEqual(a[self.c][0], (1206, 1205, 1213, 1201, 1206))
        for raw, src in ((self.tx, "tencent"), (self.sin, "sina")):
            rows, errors = quotes.parse(raw, [self.c], src)
            self.assertEqual(rows, {})
            self.assertEqual(len(errors), 1)

    def test_same_prices_do_not_override_different_turnover(self):
        a, _ = self.get(self.tx, "tencent")
        p, v, m = a[self.c]
        for other in [
            {},
            {self.c: (p, v + 51, m)},
            {self.c: (p, v, m + 2)},
            {self.c: (p[:-1] + (1207,), v, m)},
        ]:
            with self.assertRaises(ValueError):
                audit.paired(a, other)
        with self.assertRaises(ValueError):
            audit.paired({}, {})

    def test_clock_market_and_prior(self):
        for changes in [
            {30: "2026-12-25"},
            {31: "14:59:59"},
            {31: "15:09:01"},
            {32: "03"},
            {3: "12.14"},
            {2: "12.05"},
            {8: "0"},
        ]:
            r = _row(self.c, "sina", {30: audit.SESSION, 31: "15:07:00", **changes})
            with self.assertRaises(ValueError):
                self.get(r, "sina")
        self.end += timedelta(days=1)
        with self.assertRaises(ValueError):
            self.get(self.tx, "tencent")

    def test_missing_duplicate_malformed_and_wrong_code(self):
        for bad in [
            self.tx + self.tx,
            self.tx + b"fragment",
            b"",
            b";",
            self.tx + b"unknown;",
            _row("sh.600519"),
        ]:
            with self.assertRaises(ValueError):
                self.get(bad, "tencent")

    def test_manifest_tamper(self):
        with TemporaryDirectory() as folder:
            d = Path(folder)
            (d / "sources.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "证据"):
                audit.analyze(d)

    def test_read_only_first_day_capture(self):
        r = audit.analyze()
        self.assertFalse(r["trade"])
        self.assertEqual(r["later_strict"], {"sina": 301, "tencent": 301})
        self.assertGreater(r["later_received"], r["received"])
        self.assertEqual(
            (r["paired"], r["holdings"], r["stocks"], r["both_rejected_held"]),
            (301, 59, 43, 14),
        )
        self.assertEqual(sum(r["strict_rejections"]["tencent"].values()), 116)
        self.assertEqual(sum(r["strict_rejections"]["sina"].values()), 291)
        self.assertEqual(
            r["estimated_pnl_fen"],
            {"AI 量价": 1414233, "AI 多因子": 549665, "低波动趋势": 280854},
        )
        if (audit.HOME / "closing_files.json").exists():
            self.assertEqual(r["confirmed_matches"], 44)
