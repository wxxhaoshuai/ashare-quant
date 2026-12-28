"""Audited synthetic equity paths. No observation or simulation account is read."""

import unittest
from math import log

from p0.stability import review

_IDS = {"new_factor": "test_arm"}
_DAYS = {
    "validation": [
        "2021-12-31",
        "2022-01-04",
        "2022-01-07",
        "2022-01-14",
        "2022-12-30",
        "2023-12-29",
        "2024-12-31",
    ],
    "recent": [
        "2024-12-31",
        "2025-01-02",
        "2025-01-03",
        "2025-01-10",
        "2025-01-17",
        "2025-12-31",
        "2026-01-02",
        "2026-12-11",
    ],
}
_PATHS = {
    "validation": {"price": [100] * 7, "test_arm": [100, 100, 100, 110, 120, 132, 145]},
    "recent": {
        "price": [100, 100, 100, 118, 120, 121, 121, 123],
        "test_arm": [100, 102, 100, 120, 132, 139, 140, 147],
    },
}


def _ledger(overrides=None):
    records, nav = [], {}
    for sample, dates in _DAYS.items():
        arms = {"price": {}, "test_arm": {}}
        nav[sample] = {"dates": dates.copy(), "arms": arms}
        for mode in ("standard", "double", "prefunded"):
            for arm, modes in arms.items():
                units = (overrides or {}).get((sample, mode, arm), _PATHS[sample][arm])
                curve = [v * 1_000_000 for v in units]
                modes[mode] = curve
                yearly = []
                for year in sorted({d[:4] for d in dates[1:]}):
                    ix = [i for i, d in enumerate(dates) if i and d.startswith(year)]
                    start, end = curve[ix[0] - 1], curve[ix[-1]]
                    yearly.append(
                        {
                            "year": year,
                            "start_fen": start,
                            "end_fen": end,
                            "net_fen": end - start,
                            "cost_fen": 3,
                            "dividend_fen": 7,
                            "price_fen": end - start - 4,
                        }
                    )
                records.append(
                    {
                        "sample": sample,
                        "arm": arm,
                        "scenario": mode,
                        "anchor": dates[0],
                        "first": dates[1],
                        "last": dates[-1],
                        "days": len(dates) - 1,
                        "start_fen": curve[0],
                        "end_fen": curve[-1],
                        "cost_fen": len(yearly) * 3,
                        "net_fen": curve[-1] - curve[0],
                        "total": curve[-1] / curve[0] - 1,
                        "vs_price": (curve[-1] - arms["price"][mode][-1]) / curve[0],
                        "pnl": {"by_year": yearly},
                        "open_within": True,
                        "upper_within": True,
                        "open_dd": 0.25,
                        "upper": 0.25,
                    }
                )
    return {"accounts": records[::-1], "nav": nav}


def _check(ledger):
    return review(ledger, _IDS)[0]["new_factor"]


class TestStability(unittest.TestCase):
    def test_annual_denominator_and_terminal_date(self):
        checks, annual, stress = review(_ledger(), _IDS)
        self.assertEqual(set(checks), set(_IDS))
        self.assertEqual(len(annual), 30)
        self.assertEqual(len(stress), 2)
        self.assertEqual(set(annual.factor), {"new_factor", "price"})
        self.assertEqual(set(annual["mode"]), {"standard", "double", "prefunded"})
        self.assertTrue((annual[annual.factor == "price"].difference == 0).all())
        y = annual[
            (annual.factor == "new_factor")
            & (annual.year == "2026")
            & (annual["mode"] == "standard")
        ].iloc[0]
        self.assertEqual((y["first"], y["last"]), ("2026-01-02", "2026-12-11"))
        self.assertEqual((y.start_fen, y.end_fen), (139_000_000, 147_000_000))
        self.assertAlmostEqual(y.total, 8 / 139)
        self.assertAlmostEqual(y.difference, 8 / 139 - 2 / 121)
        self.assertEqual(
            checks["new_factor"],
            {
                "prefunded": True,
                "positive_years": 5,
                "winning_years": 5,
                "drop_week": True,
                "stable_extra": True,
            },
        )

    def test_separate_maxima_cash_week_and_cross_year_week(self):
        _, _, stress = review(_ledger(), _IDS)
        z = stress.set_index("sample").loc["recent"]
        # Jan 2 and 3 are one flat week, Dec 31 and Jan 2 one ISO week.
        self.assertEqual((z.weeks, z.positive_weeks, z.winning_weeks), (5, 4, 4))
        self.assertEqual(z.best_week, "2025-01-10")
        self.assertEqual(z.best_edge_week, "2025-01-17")
        self.assertAlmostEqual(z.best_log, log(1.2))
        self.assertAlmostEqual(z.best_edge_log, log(1.1) - log(120 / 118))
        self.assertAlmostEqual(z.total, 0.47)
        self.assertAlmostEqual(z.edge, 147 / 123 - 1)
        self.assertAlmostEqual(z.after_drop, 1.1 * (140 / 132) * (147 / 140) - 1)
        self.assertAlmostEqual(
            z.edge_after_drop, (1.2 * (147 / 132)) / (1.18 * (123 / 120)) - 1
        )
        # The validation final Tuesday counts. An exact tie resolves to the first week.
        v = stress.set_index("sample").loc["validation"]
        self.assertEqual(v.best_week, "2022-01-14")
        self.assertAlmostEqual(v.after_drop, 1.45 / 1.1 - 1)

    def test_cash_only_path_and_strict_zero(self):
        x = _ledger({("validation", "standard", "test_arm"): [100] * 7})
        checks, _, stress = review(x, _IDS)
        z = stress.set_index("sample").loc["validation"]
        self.assertEqual((z.weeks, z.positive_weeks, z.winning_weeks), (5, 0, 0))
        self.assertEqual(z.best_week, "2022-01-07")
        self.assertEqual((z.after_drop, z.edge_after_drop), (0, 0))
        self.assertFalse(checks["new_factor"]["drop_week"])
        x = _ledger(
            {
                ("recent", "standard", "test_arm"): [
                    100,
                    100,
                    100,
                    110,
                    110,
                    110,
                    110,
                    110,
                ],
                ("recent", "standard", "price"): [100, 100, 100, 100, 99, 98, 98, 98],
            }
        )
        z = review(x, _IDS)[2].set_index("sample").loc["recent"]
        self.assertEqual(z.after_drop, 0)
        self.assertGreater(z.edge_after_drop, 0)
        self.assertFalse(_check(x)["drop_week"])

    def test_positive_own_but_zero_relative_after_drop(self):
        x = _ledger(
            {
                ("recent", "standard", "price"): [
                    100,
                    100,
                    100,
                    100,
                    110,
                    110,
                    110,
                    120,
                ],
                ("recent", "standard", "test_arm"): [
                    100,
                    100,
                    100,
                    120,
                    132,
                    132,
                    132,
                    144,
                ],
            }
        )
        z = review(x, _IDS)[2].set_index("sample").loc["recent"]
        self.assertGreater(z.after_drop, 0)
        self.assertEqual(z.edge_after_drop, 0)
        self.assertFalse(_check(x)["stable_extra"])

    def test_four_year_rule_standard_only(self):
        key = ("validation", "standard", "test_arm")
        a = _check(
            _ledger(
                {
                    key: [100, 100, 100, 110, 120, 120, 145],
                    ("recent", "double", "test_arm"): [100] * 8,
                }
            )
        )
        self.assertEqual((a["positive_years"], a["winning_years"]), (4, 4))
        self.assertTrue(a["stable_extra"])
        a = _check(_ledger({key: [100, 100, 100, 110, 120, 120, 120]}))
        self.assertTrue(a["drop_week"])
        self.assertEqual((a["positive_years"], a["winning_years"]), (3, 3))
        self.assertFalse(a["stable_extra"])
        b = _check(
            _ledger(
                {
                    ("validation", "standard", "price"): [
                        100,
                        100,
                        100,
                        100,
                        105,
                        120,
                        140,
                    ]
                }
            )
        )
        self.assertEqual((b["positive_years"], b["winning_years"]), (5, 3))
        self.assertFalse(b["stable_extra"])

    def test_prefunding_both_segments_and_drawdowns(self):
        for sample in _DAYS:
            for value, flag in (("upper", "upper_within"), ("open_dd", "open_within")):
                x = _ledger()
                row = next(
                    r
                    for r in x["accounts"]
                    if r["sample"] == sample
                    and r["arm"] == "test_arm"
                    and r["scenario"] == "prefunded"
                )
                row[value], row[flag] = 0.25001, False
                check = _check(x)
                self.assertFalse(check["prefunded"])
                self.assertFalse(check["stable_extra"])
        for own, base in ((100, 90), (120, 120), (110, 120)):
            x = _ledger(
                {
                    ("recent", "prefunded", "test_arm"): [100] * 7 + [own],
                    ("recent", "prefunded", "price"): [100] * 7 + [base],
                }
            )
            self.assertFalse(_check(x)["prefunded"])

    def test_reject_noninteger_or_nonpositive_fen_and_broken_annual_totals(self):
        for bad in (0, -1, 100_000_000.0, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                x = _ledger()
                x["nav"]["recent"]["arms"]["price"]["double"][1] = bad
                _check(x)
        for k in ("start_fen", "end_fen", "price_fen", "dividend_fen", "cost_fen"):
            with self.subTest(key=k), self.assertRaises(ValueError):
                x = _ledger()
                x["accounts"][0]["pnl"]["by_year"][-1][k] += 1
                _check(x)
        x = _ledger()
        x["accounts"][0]["pnl"]["by_year"][0]["price_fen"] += 0.0
        with self.assertRaises(ValueError):
            _check(x)

    def test_reject_terminal_date_and_missing_duplicate_or_wrong_scenario(self):
        x = _ledger()
        x["nav"]["recent"]["dates"][-1] = "2026-12-14"
        for r in x["accounts"]:
            if r["sample"] == "recent":
                r["last"] = "2026-12-14"
        with self.assertRaises(ValueError):
            _check(x)
        for key, value in (
            ("vs_price", -0.3),
            ("total", 0),
            ("days", -1),
            ("scenario", "x"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                x = _ledger()
                x["accounts"][0][key] = value
                _check(x)
        x = _ledger()
        x["accounts"].append(x["accounts"][0])
        with self.assertRaises(ValueError):
            _check(x)
        with self.assertRaises(ValueError):
            review(_ledger(), {"alias": "price"})


if __name__ == "__main__":
    unittest.main()
