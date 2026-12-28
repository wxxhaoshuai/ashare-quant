import json
import unittest
from datetime import datetime

from breadth.indicators import ARCHIVE, SHANGHAI, diagnostics, snapshot
from breadth.study import gated


class BreadthTests(unittest.TestCase):
    def sample(self):
        timestamp = int(datetime(2026, 12, 16, 15, 10, tzinfo=SHANGHAI).timestamp())
        rows = []
        for code, name, counts in [
            ("000001", "上证指数", (631, 1678, 45)),
            ("399106", "深证综指", (801, 2072, 67)),
            ("399006", "创业板指", (465, 913, 33)),
        ]:
            rows.append(
                {
                    "f12": code,
                    "f14": name,
                    "f124": timestamp,
                    "f104": counts[0],
                    "f105": counts[1],
                    "f106": counts[2],
                    "f3": 129 if code == "399006" else -15,
                    "f2": 235921,
                }
            )
        return {"rc": 0, "data": {"diff": rows}}

    def test_overlapping_market_and_flat_denominator(self):
        row = snapshot(self.sample(), "2026-12-16")
        self.assertEqual(
            (row["up"], row["down"], row["flat"], row["n"]), (1432, 3750, 112, 5294)
        )
        self.assertAlmostEqual(row["ratio"], 1432 / 5294)
        self.assertTrue(row["divergence"])
        self.assertEqual(row["markets"]["399006"]["change"], 0.0129)

    def test_invalid_dates_and_duplicate(self):
        r = self.sample()
        with self.assertRaises(ValueError):
            snapshot(r, "2026-12-17")
        r["data"]["diff"][1]["f124"] -= 3600
        with self.assertRaises(ValueError):
            snapshot(r, "2026-12-16")
        r = self.sample()
        r["data"]["diff"].append(r["data"]["diff"][0])
        with self.assertRaises(ValueError):
            snapshot(r, "2026-12-16")

    def test_bad_coverage(self):
        for args in [(-1, 5, 0), (0, 0, 0), (0, 1, 0.5)]:
            with self.assertRaises(ValueError):
                diagnostics(*args, 0.01)
        self.assertFalse(diagnostics(20, 20, 60, 0.01)["divergence"])

    def test_no_forced_sale_retry_and_reset(self):
        s = dict(enumerate([50, 50, 90, 90, 20, 0, 90, 0, 0]))
        weak = {"n": 100, "up": 39, "above20": 60}
        trend = {"n": 100, "up": 60, "above20": 39}
        okay = {"n": 100, "up": 40, "above20": 40}
        h = dict(enumerate([weak, okay, trend, okay, weak, weak, trend, weak, okay]))
        self.assertEqual(list(gated(s, h).values()), [0, 50, 50, 90, 20, 0, 0, 0, 0])
        self.assertEqual(gated({6: 90}, h), {6: 0})
        for n in range(len(s)):
            self.assertEqual(
                gated({k: s[k] for k in range(n)}, h),
                {k: gated(s, h)[k] for k in range(n)},
            )

    def test_missing_date_does_not_become_approval(self):
        with self.assertRaises(KeyError):
            gated({"d": 50}, {})

    @unittest.skipUnless(
        (ARCHIVE / "2026-12-16.json").exists(), "optional closing archive"
    )
    def test_archived_counts(self):
        data = json.loads((ARCHIVE / "2026-12-16.json").read_bytes())
        self.assertEqual(snapshot(data, "2026-12-16")["net"], -2318)
