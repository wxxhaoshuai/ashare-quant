"""Execution edge cases and cross-checks against the initial signal research."""

import unittest

import pandas as pd

import quxian as q
from growth.goals import Trial


class DailyETFTests(unittest.TestCase):
    def setUp(self):
        self.dates = ["2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"]
        a, b, c, d = self.dates
        self.trial = Trial("short", a, b, d, False)
        self.tape = [
            (b, a, 4000, 4000, 4000, 4200, 200000000, False),
            (c, b, 4200, 4200, 4200, 4200, 200000000, False),
            (d, c, 4200, 4200, 4200, 4200, 200000000, False),
        ]
        self.signals = {a: 50, b: 50, c: 0}
        self.frame = pd.DataFrame(
            {"open": [4000, 4000, 4200, 4200], "close": [4000, 4200, 4200, 4200]},
            index=self.dates,
        )

    def account(self, divs=None):
        return q.simulate(self.tape, divs or {}, self.trial, "tier", 1, self.signals)

    def test_previous_close_size_next_open_and_drift(self):
        rows = self.account()
        self.assertEqual(rows.filled.tolist(), [125000, 0, -125000])
        changed = self.tape[0]
        self.tape[0] = (*changed[:3], 4150, *changed[4:])
        self.assertEqual(self.account().wanted.tolist(), rows.wanted.tolist())

    def test_limit_order_retries_frozen_quantity(self):
        self.tape[0] = (*self.tape[0][:3], 4400, *self.tape[0][4:])
        rows = self.account()
        self.assertEqual(rows.reason.iloc[0], "limit")
        self.assertEqual(rows.filled.tolist(), [0, 125000, -125000])

    def test_dividend_paid_after_sale_and_tamper_detection(self):
        divs = {self.dates[2]: (60, self.dates[3])}
        rows = self.account(divs)
        self.assertEqual(rows.pending.tolist(), [0, 750000, 0])
        self.assertEqual(rows.paid.tolist(), [0, 0, 750000])
        q.audit(rows, self.frame, divs, self.trial, 1, False)
        rows.loc[1, "cash"] += 1
        with self.assertRaisesRegex(ValueError, "cash"):
            q.audit(rows, self.frame, divs, self.trial, 1, False)

    def test_signal_leak_is_rejected(self):
        rows = self.account()
        rows.loc[0, "signal"] = self.dates[1]
        with self.assertRaisesRegex(ValueError, "lookahead"):
            q.audit(rows, self.frame, {}, self.trial, 1, False)

    @unittest.skipUnless(
        (q.FOLDER / "daily.csv").exists() and (q.STUDY / "results/tier.csv").exists(),
        "optional ETF study",
    )
    def test_full_targets_match_original_on_every_execution_day(self):
        rows = pd.read_csv(q.FOLDER / "daily.csv")
        for name in ("tier", "and"):
            old = pd.read_csv(
                q.STUDY / f"results/{name}.csv", nrows=969, index_col="date"
            )
            new = rows[(rows.rule == name) & (rows.scenario == "standard")].set_index(
                "date"
            )
            pd.testing.assert_series_equal(
                old.target, new.target_pct / 100, check_names=False
            )
