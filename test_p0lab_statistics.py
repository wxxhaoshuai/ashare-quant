"""Synthetic cash accounting, covered controls, readiness and data-integrity checks."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha.common import read
from p0lab import BASE, DATES, MODES, PLAN, SLOW, check, panel
from p0lab import statistics as s
from test_p0lab_panel import make


def account(trade=24000, div=1200, fee=220, turn=9.2):
    net = trade + div - fee
    return {
        "scenario": "standard",
        "sample": "recent",
        "start_fen": 100_000_000,
        "end_fen": 100_000_000 + net,
        "net_fen": net,
        "total": net / 1e8,
        "pnl": {"price_fen": trade, "dividend_fen": div},
        "cost_fen": fee,
        "open_within": True,
        "upper_within": True,
        "fills": 135,
        "turnover": turn,
    }


class MatchedChecks(TestCase):
    def test_price_dividend_and_fees(self):
        a = account(300, 200, 5)
        b = account(380, 120, 7)
        d = s.split(a, b)
        self.assertEqual(
            [
                d[k + "_fen"]
                for k in (
                    "price_difference",
                    "dividend_difference",
                    "saved",
                    "net_difference",
                )
            ],
            [-80, 80, 2, 2],
        )
        self.assertTrue(d["pass"])
        self.assertFalse(s.split(a, a)["pass"])
        self.assertFalse(s.split(dict(a, upper_within=False), b)["pass"])
        for update in (
            {"net_fen": 9},
            {"end_fen": 1},
            {"sample": "other"},
            {"scenario": "double"},
        ):
            with self.assertRaises(ValueError):
                s.split(dict(a, **update), b)

    def test_weak_financing_cohort(self):
        f = make(1)
        raw = pd.DataFrame(columns=["code", "date", "buy"])
        credit = pd.DataFrame(np.nan, index=f.index, columns=list(panel.demand.FACTORS))
        price = f[list(panel.supply.FACTORS)]
        f["c_trim"] = np.nan
        f.loc[:1, "c_trim"] = 1
        with (
            patch.object(panel.supply, "build", return_value=price),
            patch.object(panel.demand, "build", return_value=credit),
        ):
            self.assertTrue(panel.inputs(f, None, raw).y_excess.isna().all())
            f.loc[2, "c_trim"] = 1
            with self.assertRaises(ValueError):
                panel.inputs(f, None, raw)

    def test_reconstruct_sample_and_detect_mutations(self):
        frame = make()
        frame.loc[:2, "y_excess"] = np.nan
        scores, flags, stats = panel.score(frame, read(PLAN))
        count = check.independently(scores, flags, stats)
        self.assertEqual(count, len(frame) * 12)
        for k in [SLOW, "s_y_lead", "mix_s_y_lead", "mix_x_sector_hold"]:
            altered = scores.copy()
            altered.loc[altered.index[-1], k] += 0.001
            with self.assertRaises(AssertionError):
                check.independently(altered, flags, stats)
        flags.loc[0, "y_lead"] = False
        with self.assertRaises(AssertionError):
            check.independently(scores, flags, stats)

    def test_two_references_and_low_coverage(self):
        self.assertEqual(len(set(s.comparisons())), 25)
        pairs = {(a, b): {"account": True, "extra": True} for a, b in s.comparisons()}
        tests = {
            (a, b, m, e): True
            for a, b in s.comparisons()
            for e in DATES
            for m in MODES[:2]
        }
        tests["s_y_entropy", SLOW, "double", "recent"] = False
        tests["s_y_excess", "y_excess", "double", "recent"] = False
        rank = {"passed": dict.fromkeys(panel.catalog(), True)}
        weeks = [
            {
                "epoch": e,
                "factor": k,
                "signal": i,
                "active": active,
                "used": (300 if active else 0),
            }
            for k in panel.catalog()
            for e, n in zip(DATES, [152, 100])
            for i in range(n)
            for active in [
                e == DATES[0] or i < ({"x_price_mass": 79, "y_lead": 80}.get(k, 100))
            ]
        ]
        windows = [
            {
                "arm": k,
                "scenario": m,
                "sample": "validation",
                "doubled": False,
                "hit": False,
                "total": 0,
            }
            for k in panel.catalog()
            for m in MODES
            for _ in range(13)
        ]
        with (
            patch.object(s, "intervals", return_value=(tests, None, None, None)),
            patch.object(s, "budget", return_value=(pairs, None, None, None)),
        ):
            summary, _ = s.decide(
                rank, {"windows": windows}, pd.DataFrame(weeks), read(PLAN)
            )
        passed = summary["passed"]
        self.assertIn("x_price_mass", passed["net"])
        self.assertNotIn("x_price_mass", passed["account"])
        self.assertIn("y_lead", passed["stable"])
        self.assertNotIn("s_y_entropy", passed["stable"])
        self.assertIn("s_y_excess", passed["stable"])
        self.assertEqual(len(passed["stable"]), 10)

    def test_no_information_no_increment(self):
        cfg = read(PLAN)
        data = np.zeros((100, 2))
        data[:, 1] = np.arange(100)
        boxes, meta = s.evidence.bounds(
            data, {**cfg["method"], "replications": 100}, 784
        )
        self.assertTrue(all(r["effective"] == 1 for r in meta))
        self.assertTrue(all(np.isnan(t[0, 0]) and t[1, 0] > 0 for t in boxes.values()))
        self.assertEqual(s.required("x_price_mass"), [BASE])
        self.assertEqual(s.required("s_x_price_mass"), [BASE, SLOW])
