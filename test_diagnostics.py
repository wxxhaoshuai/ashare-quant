"""Tests for the out-of-sample boundary, price checks, and post-trial ETF controls."""

import json
import unittest
from unittest.mock import patch

import pandas as pd

from etf import CAPITAL, fee, fill, intent, run_account, turnover, verify
from etf_data import FILE, FOLDER, actions, prices
from evaluation import OUT, latest
from freshness import classify, plan
from fund_checks import CACHE
from ingest import DATA, ROOT
from integrity import submission


@unittest.skipUnless((DATA / "announcements/3006324.pdf").is_file(), "requires archived adjustment")
class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.event, cls.old, cls.new = plan()

    def test_list_still_stale_with_today_label(self):
        day = self.event.effective
        self.assertEqual(day, "2026-12-14")
        check = classify(day, day, self.old, self.new, self.old, day)
        self.assertEqual(check["missing_count"], 30)
        self.assertEqual(check["state"], "previous_basket")

    def test_stale_vintage_and_future_stamp_fail(self):
        d = self.event.effective
        self.assertEqual(classify(d, d, self.old, self.new, self.new, "2026-12-11")["state"], "review")
        with self.assertRaisesRegex(ValueError, "data vintage"):
            classify(d, d, self.old, self.new, self.new, "2026-12-15")

    def test_effective_session_cannot_certify_later_session(self):
        d = self.event.effective
        self.assertEqual(classify(d, d, self.old, self.new, self.new, d)["state"], "current")
        other = classify("2026-12-15", d, self.old, self.new, self.new, "2026-12-15")
        self.assertNotEqual(other["state"], "current")


class FundTests(unittest.TestCase):
    def test_mills_to_fen(self):
        self.assertEqual(turnover(100, 3453), 34530)
        self.assertEqual(turnover(-100, 3453), 34530)
        with self.assertRaises(ValueError):
            turnover(10, 3453)
        self.assertEqual(fee(34530, 1), 517)
        self.assertEqual(fee(34530, 2), 1034)

    def test_stress_and_no_overspending(self):
        price = 3453
        value = turnover(100, price)
        self.assertEqual(fill(100, price, price, value, 0, 10**8, 1), (0, 0, "cash"))
        partial = fill(200, price, price, value + fee(value, 1), 0, 10**8, 1)
        self.assertEqual(partial, (100, 517, "partial"))
        self.assertEqual(fill(100, price, price, value + fee(value, 1), 0, 10**8, 2), (0, 0, "cash"))
        self.assertEqual(fill(100, price, price, CAPITAL, 0, 10**3, 1)[2], "capacity")
        self.assertEqual(fill(100, 3300, 3000, CAPITAL, 0, 10**8, 1)[2], "limit")
        self.assertEqual(fill(-100, 2700, 3000, CAPITAL, 100, 10**8, 1)[2], "limit")
        with self.assertRaisesRegex(ValueError, "short selling"):
            fill(-100, 3000, 3000, CAPITAL, 0, 10**8, 1)

    def test_same_trend_and_idle_band(self):
        self.assertEqual(intent("timing", CAPITAL, 0, 4000, True, 0), 245000)
        self.assertEqual(intent("timing", CAPITAL, 0, 4000, False, 0), 122500)
        self.assertEqual(intent("timing", CAPITAL, 244900, 4000, True, 0), 0)
        self.assertEqual(intent("hold", CAPITAL, 244900, 4000, False, 40000), 100)
        self.assertEqual(intent("hold", CAPITAL, 244900, 4000, True, 0), 0)
        with self.assertRaisesRegex(ValueError, "registered"):
            intent("optimized", CAPITAL, 0, 4000, True, 0)

    @unittest.skipUnless(
        FILE.is_file() and (FOLDER / "protocol.json").is_file(), "requires ETF archive"
    )
    def test_real_distributions_and_untampered_ledger(self):
        df = prices()
        divs = actions(df)
        self.assertEqual(len(divs), 10)
        self.assertEqual(df.index[-1], "2024-12-31")
        self.assertEqual(divs["2024-01-18"], (69, "2024-01-23"))
        r = run_account(df, divs, "comparison", "hold", 1)
        self.assertEqual(verify(r, df, divs, 1), 969)
        self.assertEqual(r.paid.sum(), r.earned.sum())
        self.assertTrue((r.loc[r.date == "2024-01-18", "pending"] > 0).all())
        self.assertTrue((r.loc[r.date == "2024-01-23", "paid"] > 0).all())
        r.loc[1, "cash"] += 1
        with self.assertRaisesRegex(ValueError, "balance"):
            verify(r, df, divs, 1)

    @unittest.skipUnless((CACHE / "comparison.parquet").exists(), "requires price checks")
    def test_closing_prices_with_restricted_shares(self):
        d = pd.read_parquet(CACHE / "comparison.parquet")
        self.assertEqual(d.groupby("date").size().tolist(), [300] * 6)
        self.assertFalse(d.duplicated(["code", "date"]).any())
        self.assertEqual((d.restricted > 0).sum(), 4)
        self.assertTrue(
            (d.fair_value_fen - d.restricted_value_fen == (d.shares - d.restricted) * d.close_fen).all()
        )


@unittest.skipUnless((OUT / "reserved-completed.json").is_file(), "trial not completed")
class TrialBoundary(unittest.TestCase):
    def test_no_post_hoc_promotion(self):
        result = submission()
        r = json.loads(latest(True).read_bytes())
        self.assertEqual(set(r["results"]), {"equal", result["locked"]})
        self.assertEqual(result["eligible"], r["candidate"])
        for name, failed in result["failures"].items():
            if failed:
                self.assertNotEqual(name, result["eligible"])
        self.assertFalse(r["candidate"] == "equal")

    def test_resubmission_blocked(self):
        import reserved_data

        with self.assertRaisesRegex(ValueError, "cannot be republished"):
            reserved_data.build(False)

    def test_corrupt_marker_rejected(self):
        import integrity

        old = integrity.read

        def read(path):
            payload = old(path)
            if path.name == "reserved-started.json":
                payload["candidate"] = "equal"
            return payload

        with patch.object(integrity, "read", read):
            with self.assertRaisesRegex(ValueError, "unregistered"):
                submission()

    def test_report_decision_agrees(self):
        output = ROOT / "reports" / "index.html"
        if not output.exists():
            self.skipTest("dashboard not yet built")
        contents = output.read_text()
        self.assertIn("const archive=", contents)
        data = json.JSONDecoder().raw_decode(contents.split("const archive=", 1)[1])[0]
        for phase in ["reserved", "dev"]:
            rec = json.loads(latest(phase == "reserved").read_bytes())
            self.assertEqual(data[phase]["results"], rec["results"])
            self.assertEqual(data[phase]["candidate"], rec["candidate"])
