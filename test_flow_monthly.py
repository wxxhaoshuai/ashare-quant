"""Calendar-month reporting tests independent of the investing rules."""

import csv
import unittest
from fractions import Fraction

from flow import REPORT
from flow.monthly import compare


class MonthlyPair(unittest.TestCase):
    def setUp(self):
        self.dates = [
            "2024-12-31",
            "2025-01-03",
            "2025-01-27",
            "2025-02-05",
            "2025-03-07",
        ]

    def test_cash_difference_and_return_difference_can_disagree(self):
        # A gains 15 on 200, B gains 10 on 100 in February.
        a = [100, 150, 200, 215, 215]
        b = [100, 100, 100, 110, 110]
        r = compare(self.dates, self.dates[1], a, b)
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (1, 1, 1))
        first, second, last = r["rows"]
        self.assertEqual(
            (first["sessions"], second["sessions"], last["sessions"]), (2, 1, 1)
        )
        self.assertLess(second["spread"], 0)
        self.assertEqual(second["delta_fen"], 5)
        self.assertTrue(last["period_cutoff"])
        self.assertEqual(r["delta_fen"], 105)

    def test_activation_and_calendar(self):
        a = [100, 110, 111, 120, 123]
        b = [100, 110, 111, 115, 118]
        c = compare(self.dates, self.dates[3], a, b)
        self.assertEqual((c["months"], c["wins"], c["losses"]), (2, 1, 1))
        self.assertFalse(c["rows"][0]["active"])
        with self.assertRaises(ValueError):
            compare(self.dates, self.dates[2], a, b)
        with self.assertRaises(ValueError):
            compare(self.dates, self.dates[4], a, b)
        with self.assertRaises(ValueError):
            compare(self.dates, self.dates[3], a, b[1:])

    @unittest.skipUnless(
        (REPORT / "flow_exchange_monthly.csv").is_file(), "需已发布的融资对照"
    )
    def test_compare_all_exports_directly_to_daily_closes(self):
        def read(key):
            with (REPORT / f"flow_exchange_{key}.csv").open(encoding="utf-8-sig") as f:
                yield from csv.DictReader(f)

        nav = {}
        for x in read("nav"):
            nav.setdefault((x["model"], x["pool"], x["mode"]), {})[x["date"]] = int(
                x["equity"]
            )
        wins = {}
        counts = {}
        totals = {}
        for r in read("monthly"):
            pair = (r["pair"], r["mode"])
            series = []
            for pool in (r["pool"], r["control"]):
                days = nav[r["model"], pool, r["mode"]]
                last = max(d for d in days if d[:7] == r["month"])
                self.assertEqual(r["last"], last)
                prev = max((d for d in days if d[:7] < r["month"]), default=None)
                start = days[prev] if prev else 100000000
                series.append(Fraction(days[last], start) - 1)
            delta = series[0] - series[1]
            self.assertAlmostEqual(float(delta), float(r["spread"]), places=12)
            self.assertEqual(int(r["comparison"]), int(delta > 0) - int(delta < 0))
            if r["active"] == "True":
                wins[pair] = wins.get(pair, 0) + int(delta > 0)
                counts[pair] = counts.get(pair, 0) + 1
                totals[pair] = totals.get(pair, 0) + int(r["delta_fen"])
            else:
                self.assertEqual(r["pair"], "learned")
                self.assertEqual(delta, 0)
        self.assertEqual(len(counts), 9)
        for k, v, n, g in [
            ("combined", 11, 24, 5555336),
            ("price", 10, 24, -2664131),
            ("learned", 5, 11, -624906),
        ]:
            self.assertEqual(
                (wins[k, "standard"], counts[k, "standard"], totals[k, "standard"]),
                (v, n, g),
            )
