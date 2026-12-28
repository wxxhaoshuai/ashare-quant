"""Regression tests for as-of signals, independent controls and offline exports."""

import csv
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from growth.design import load
from regime import REPORTS, RULES, forward, probe, state
from regime.analysis import attribution, note
from regime.portfolio import ceiling
from regime.report import export_accounts, export_orders, export_weeks, sheet
from regime.review import portfolios
from regime.study import INDEX_FILE, read

SPEC = load(RULES)
RULES_V1 = SPEC["rules"]


class MarketStates(unittest.TestCase):
    def test_boundaries(self):
        def flag(*x):
            return state.classify(*x, RULES_V1)[0]

        self.assertEqual(flag(0.1, 0.01, 0.6, 0, 0.2), "rise")
        self.assertEqual(flag(-0.1, -0.01, 0.4, 0.09, 0.2), "fall")
        self.assertEqual(flag(-0.1, 0.01, 0.1, 0.05, 0.2), "mixed")
        self.assertEqual(flag(0, 0.01, 0.8, 0.04, 0.15), "mixed")
        self.assertEqual(flag(0.01, 0, 0.8, 0.04, 0.15), "mixed")
        self.assertEqual(flag(0.05, 0.02, 0.59, 0, 0.01), "mixed")

    def test_stress_precedes_trend(self):
        self.assertEqual(state.classify(0.01, 0.1, 0.9, 0.10, 0.01, RULES_V1), ("stress", "peak"))
        self.assertEqual(
            state.classify(-0.01, -0.05, 0.1, 0.05, 0.30, RULES_V1), ("stress", "volatile")
        )
        self.assertEqual(state.classify(-0.01, -0.049, 0.1, 0.05, 0.30, RULES_V1)[0], "fall")

    def test_flat_is_not_above_ma(self):
        stocks = np.full((60, 300), 12.7)
        stocks[-1, :180] += 2
        r = state.indicators(np.arange(100, 220), stocks, SPEC)
        self.assertEqual((r["above"], r["eligible"], r["state"]), (180, 300, "rise"))
        self.assertAlmostEqual(r["change"], 219 / 199 - 1)

    def test_malformed_or_thin_inputs_fail_closed(self):
        for n in (121, 119):
            with self.assertRaises(ValueError):
                state.indicators(np.ones(n), np.ones((60, 201)), SPEC)
        for n in (0, 199, 301):
            with self.assertRaises(ValueError):
                state.indicators(np.ones(120), np.ones((60, n)), SPEC)
        for x in (0.0, np.nan, -5.0, np.inf):
            prices = np.ones((60, 240))
            prices[0, -1] = x
            with self.assertRaises(ValueError):
                state.indicators(np.ones(120), prices, SPEC)

    def test_treatment_differences(self):
        for status, c in {"rise": 0.98, "mixed": 0.60, "fall": 0.25, "stress": 0.1}.items():
            self.assertEqual(ceiling("off", status, SPEC), 0.98)
            self.assertEqual(ceiling("on", status, SPEC), c)
            self.assertEqual(ceiling("flat", status, SPEC), 0.60)
        with self.assertRaises(ValueError):
            ceiling("anything", "mixed", SPEC)

    def test_evidence_drops_future_fields(self):
        w = state.indicators(np.ones(120), np.ones((60, 240)), SPEC)
        w["signal"] = "2020-12-31"
        first = note(w)
        self.assertIn("2020-12-31", first)
        w.update(end="NEVER", execute="FUTURE", prediction=0.998, balance=54213, event=1)
        self.assertEqual(note(w), first)


class WalkForward(unittest.TestCase):
    def test_labels_require_entire_horizon(self):
        series = pd.Series([100, 95, 101, 103, 98], index=list("abcde"))
        r = [{"signal": d, "level": v} for d, v in series.items()]
        ends, events, returns = probe.outcomes(r, series, {"days": 3, "loss": 0.05})
        self.assertEqual(ends, ["d", "e", None, None, None])
        self.assertEqual(events, [1, 0, None, None, None])
        self.assertAlmostEqual(returns[0], 0.03)
        self.assertIsNone(returns[-1])

    def test_future_prices_change_only_unavailable_labels(self):
        values = np.tile([100.0, 110.0, 82.0, 104.0, 103.0, 107.0], 10)
        idx = pd.date_range("2020-01-01", periods=len(values)).strftime("%Y-%m-%d")
        prices = pd.Series(values, index=idx)
        rows = [
            {"signal": d, "level": v, **{name: v / 100 for name in probe.FIELDS}}
            for d, v in prices.iloc[:43].items()
        ]
        cfg = {"min_class": 2, "min_weeks": 8, "days": 2, "loss": 0.05, "alpha": 10}
        whole = probe.estimates(rows, prices, cfg)
        cropped = probe.estimates(rows, prices.iloc[:43], cfg)
        self.assertIsNotNone(whole[-1]["prediction"])
        self.assertEqual(whole[-1]["through"], idx[42])
        self.assertIsNone(cropped[-1]["event"])
        self.assertEqual([w["prediction"] for w in whole], [w["prediction"] for w in cropped])

    def test_nonoverlapping_outcomes(self):
        ds = [
            {"signal": i, "end": i + 3, "prediction": 0.5, "event": 0, "naive": 0.2}
            for i in range(8)
        ]
        scores = probe.scores(ds)
        self.assertEqual(scores["disjoint"]["n"], 3)
        self.assertAlmostEqual(scores["all"]["model"], 0.25)
        self.assertAlmostEqual(scores["all"]["baseline"], 0.04)


class LiveBoundary(unittest.TestCase):
    def test_week_end_and_clock(self):
        fri = "2026-12-11"
        self.assertEqual(forward.cutoff(fri, "2026-12-14", fri + "T20:00:00+08:00"), [])
        self.assertEqual(len(forward.cutoff(fri, "2026-12-14", fri + "T20:00:01+08:00")), 1)
        self.assertEqual(
            len(forward.cutoff("2026-12-14", "2026-12-15", "2026-12-14T21:00:00+08:00")), 2
        )
        self.assertEqual(
            forward.cutoff("2026-12-10", "2026-12-14", "2026-12-10T11:15:00+00:00"), []
        )
        for stamp in [fri + "T19:30:00", fri + "T14:00:00+08:00", "2026-12-12T19:30:00+08:00"]:
            with self.assertRaises(ValueError):
                forward.cutoff(fri, "2026-12-14", stamp)

    def test_short_history_only_before_listing(self):
        ds = ["2026-12-10", "2026-12-11", "2026-12-14"]
        self.assertEqual(forward.expected_dates(ds, ds[1]), ds[1:])
        with self.assertRaises(ValueError):
            forward.expected_dates(ds, "2026-12-16")

    def test_absent_today_is_not_an_observation(self):
        with patch.object(forward, "STORE", Path(__file__).parent / "unavailable-test-dir"):
            self.assertIsNone(forward.latest())
            self.assertEqual(
                forward.most_recent_week({"signal": "2026-12-11"}), {"signal": "2026-12-11"}
            )

    def test_current_receipt(self):
        r = forward.latest()
        if not r:
            self.skipTest("no public observation")
        self.assertFalse(r["signal_generated"] or r["broker_enabled"])
        self.assertEqual(r["observation"] is None, bool(r["reasons"]))
        self.assertEqual(r["checked"], 300)

    def test_gap_after_ipo_cannot_be_ignored(self):
        receipts = sorted(forward.STORE.glob("*/*/receipt.json"))
        if not receipts:
            self.skipTest("no current coverage panel")
        loc = receipts[-1].parent
        r = load(loc / "receipt.json")
        days, _ = forward.window(pd.read_parquet(loc / "calendar.parquet"), r["session"])
        names = set(r["listings"])
        b = pd.read_parquet(loc / "bars.parquet")
        i = pd.read_parquet(loc / "index.parquet")
        with self.assertRaises(ValueError):
            forward.assess(days, names, b.drop(b.index[48]), i, SPEC, r["listings"])
        with self.assertRaises(ValueError):
            forward.assess(days, names, b, i.iloc[:-1], SPEC, r["listings"])
        actual = forward.assess(days, names, b, i, SPEC, r["listings"])
        self.assertLessEqual(actual["eligible"], sum(d <= days[0] for d in r["listings"].values()))


@unittest.skipUnless(INDEX_FILE.exists(), "no registered study")
class StudyIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = read()

    def test_registered_arms(self):
        a = portfolios(self.study, SPEC)
        self.assertEqual(a["accounts"], 2 * 3 * 3 * 74)
        self.assertEqual(a["max_difference_fen"], 0)
        self.assertEqual(self.study["dates"][-1], "2024-12-31")
        self.assertEqual(len(self.study["weeks"]), 408)
        self.assertEqual(len([w for w in self.study["diagnostic"] if w["end"] is None]), 4)

    def test_v2_continuous_and_exit_baseline(self):
        x = self.study["result"]["peaks_leader"]["standard"]["off"]
        self.assertEqual(x["full"]["end_fen"], 173640846)
        self.assertEqual(x["summary"]["cash_hits"], 17)
        self.assertEqual(x["summary"]["fixed_hits"], 1)
        self.assertIsNone(x["full"]["exit_day"])

    def test_both_attributions_balance(self):
        for cases in self.study["result"].values():
            for panel in cases.values():
                out = attribution(self.study["weeks"], panel)
                delta = panel["on"]["path"][-1] - panel["off"]["path"][-1]
                for k in ("states", "sides"):
                    self.assertEqual(sum(d["diff"] for d in out[k].values()), delta)

    def test_csv_round_trip(self):
        for rows, n in (
            (export_accounts(self.study, SPEC), 1332),
            (export_weeks(self.study), 408),
            (export_orders(self.study, SPEC), 7344),
        ):
            lines = list(csv.reader(io.StringIO(sheet(rows))))
            self.assertEqual(len(lines), n + 1)
            self.assertTrue(all(len(line) == len(lines[0]) for line in lines))

    def test_html_never_connects_to_a_vendor(self):
        text = (Path(__file__).parent / "regime/dashboard.html").read_text()
        self.assertEqual(text.count("/*REGIME*/null"), 1)
        self.assertIn("default-src 'none'", text)
        self.assertNotIn("fetch(", text)
        self.assertNotIn("https://", text)
        if (REPORTS / "regime.html").is_file():
            self.assertNotIn("/*REGIME*/null", (REPORTS / "regime.html").read_text())


if __name__ == "__main__":
    unittest.main()
