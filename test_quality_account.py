"""Independent execution checks for the frozen announcement-quality study."""

import json
import unittest
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd

from features import CONFIG, Panel
from growth.goals import Trial
from ingest import DATA
from ledger import Action
from quality import plan
from quality.account import replay, schedule, trials
from quality.market import history
from quality.snapshot import SAVED_DB
from quality.study import before_returns
from surprise import DB

A, B = "sh.600000", "sh.600001"
START = 100_000_000  # fen


def event(key="one", code=A, day="2024-03-01", **overrides):
    return {
        "key": key,
        "code": code[3:],
        "date": day,
        "arms": "AB",
        "expected": 10_000_000_000,
        "low": 12_000_000_000,
        **overrides,
    }


class SimulatedMarket(unittest.TestCase):
    def setUp(self):
        # Twenty past sessions followed by Monday and twenty-five further sessions.
        self.days = (
            pd.bdate_range("2024-02-05", periods=46).strftime("%Y-%m-%d").tolist()
        )
        self.t = 20
        self.assertEqual(self.days[self.t], "2024-03-04")
        frame = pd.MultiIndex.from_product(
            [[A, B], self.days], names=["code", "date"]
        ).to_frame(index=False)
        for key in ("open", "high", "low", "close", "preclose"):
            frame[key] = 1000
        frame["tradestatus"] = True
        frame["isST"] = False
        frame["amount"] = 100_000_000
        frame["volume"] = 10_000_000
        self.p = Panel(frame, self.days)
        self.m = SimpleNamespace(
            days=self.days,
            panel=self.p,
            begin=self.t,
            actions={},
            conversions={},
            cfg=json.loads(CONFIG.read_bytes()),
            index=np.full(len(self.days), 5000.0),
        )
        self.rules = plan()

    def simulate(self, *rows, scale=1, length=26, start=0, arm="A"):
        i = self.t + start
        trial = Trial(
            "full", self.days[i - 1], self.days[i], self.days[i + length - 1], False
        )
        return replay(self.m, self.rules, trial, schedule(self.m, rows, arm), scale)

    def test_weekend_priority_and_no_future_inputs(self):
        later = event("later", B, self.days[self.t])
        rows = [
            event("b", B, "2024-03-02"),
            later,
            event(),
            event(
                "loss", B, "2024-03-03", low=-5_000_000_000, expected=-20_000_000_000
            ),
        ]
        scheduled = schedule(self.m, rows, "A")
        self.assertEqual([x.key for x in scheduled[self.t]], ["loss", "one", "b"])
        self.assertEqual([x.key for x in scheduled[self.t + 1]], ["later"])
        revised = [
            {
                **r,
                "windows": {"20": {"excess": 999}},
                "settlement": {"actual": -1},
                "next_year": {"higher": False},
            }
            for r in rows
        ]
        self.assertEqual(scheduled, schedule(self.m, revised, "A"))
        self.assertFalse(schedule(self.m, rows, "C"))

    def test_exact_round_trip_fees_initial_drawdown_and_t_plus_one(self):
        for k in (1, 2):
            with self.subTest(scale=k):
                result = self.simulate(event(), scale=k)
                (x,) = result["trades"]
                self.assertEqual(
                    (x["entry"], x["exit"], x["days"]),
                    (self.days[20], self.days[40], 20),
                )
                self.assertEqual(
                    (x["qty"], x["buy_fen"], x["sale_fen"]),
                    (5000, 5_000_000, 5_000_000),
                )
                # 15 commission + 25 impact + 0.50 transfer each way and 25 stamp on sale.
                self.assertEqual(x["fees"], 10_600 * k)
                self.assertEqual(x["pnl_fen"], -10_600 * k)
                self.assertEqual(result["summary"]["end_fen"], START - 10_600 * k)
                self.assertAlmostEqual(
                    result["summary"]["drawdown"], 10_600 * k / START
                )
                self.assertEqual(
                    [p["sellable"] for p in result["positions"][:2]], [0, 5000]
                )
                self.assertEqual(len(result["positions"]), 20)

    def test_use_previous_close_and_liquidity_even_if_market_changes_at_open(self):
        self.p.o[20, 0] = 1080
        self.p.c[20, 0] = 1090
        self.p.adv[20, 0] = 0
        (x,) = self.simulate(event())["trades"]
        self.assertEqual(
            (x["reference"], x["qty"], x["buy_fen"]), (1000, 5000, 5_400_000)
        )
        self.p.adv[19, 0] = 1_000_000
        self.p.adv[20, 0] = 1_000_000_000
        result = self.simulate(event())
        self.assertEqual(result["trades"][0]["reason"], "liquidity")
        self.assertFalse(result["summary"]["active"])

    def test_preallocated_names_and_no_backfill(self):
        self.rules["slots"] = 1
        self.p.o[20, 0] = 1100
        result = self.simulate(
            event("second", B), event(), event("duplicate", A, low=11_900_000_000)
        )
        reasons = {x["key"]: x["reason"] for x in result["trades"]}
        self.assertEqual(
            reasons, {"one": "limit_up", "second": "slots", "duplicate": "existing"}
        )
        self.assertEqual(len(result["orders"]), 1)
        self.assertEqual(result["summary"]["fees_fen"], 0)
        self.assertEqual(result["summary"]["end_fen"], START)

    def test_reserve_excludes_same_day_sales_and_opening_rejections(self):
        self.rules["position_bps"] = 5000
        self.p.adv[:, :] = 500_000_000
        same_day = event("other", B, self.days[39])
        result = self.simulate(event(), same_day)
        self.assertEqual(result["trades"][0]["exit"], result["trades"][1]["entry"])
        self.assertEqual(result["trades"][1]["reason"], "cash_reserve")
        self.p.open_active[20, 0] = False
        result = self.simulate(event(), event("other", B))
        self.assertEqual(
            [x["reason"] for x in result["trades"]], ["suspended", "cash_reserve"]
        )
        self.assertFalse(result["summary"]["active"])

    def test_suspended_exit_then_limit_down_and_retry(self):
        self.p.open_active[40, 0] = False
        self.p.o[41, 0] = 900
        result = self.simulate(event())
        self.assertEqual(
            [r["reason"] for r in result["orders"]],
            ["filled", "suspended", "limit_down", "filled"],
        )
        (x,) = result["trades"]
        self.assertEqual((x["sell_rejects"], x["days"], x["fees"]), (2, 22, 10_600))
        self.assertEqual(x["planned_exit"], self.days[40])
        self.assertEqual(x["exit"], self.days[42])

    def test_cash_receivable_and_locked_bonus_on_exit_day(self):
        d = self.days
        action = Action(
            A, d[39], d[40], d[43], d[42], Decimal("0.4"), Decimal(0), Decimal("0.2")
        )
        self.m.actions[d[40]] = [action]
        self.p.o[40:, 0] = self.p.c[40:, 0] = self.p.prev[40:, 0] = 800
        r = self.simulate(event())
        (x,) = r["trades"]
        self.assertEqual((x["bonus"], x["distribution"]), (1000, 160_000))
        self.assertEqual([o["filled"] for o in r["orders"]], [5000, -5000, 0, -1000])
        self.assertEqual(r["orders"][2]["reason"], "unavailable_shares")
        self.assertEqual(x["days"], 22)
        self.assertEqual(x["sale_fen"], 4_800_000)
        self.assertEqual(x["pnl_fen"], -40_000 - x["fees"])
        self.assertEqual(
            [r["nav"][i]["receivable"] for i in range(20, 24)], [160_000] * 3 + [0]
        )
        self.assertEqual(r["nav"][23]["cash"] - r["nav"][22]["cash"], 160_000)
        self.assertEqual(r["nav"][23]["equity"], r["nav"][22]["equity"])

    def test_trial_starts_flat_and_marks_open_trade_without_exit_cost(self):
        self.p.c[22, 0] = 1010
        result = self.simulate(event(), length=3)
        (x,) = result["trades"]
        self.assertIsNone(x["exit"])
        self.assertEqual(x["marked_fen"], 5_050_000)
        self.assertEqual(x["pnl_fen"], 50_000 - 4050)
        self.assertIsNone(result["summary"]["win"])
        restarted = self.simulate(event(), length=2, start=1)
        self.assertEqual(restarted["trades"], [])
        self.assertFalse(restarted["summary"]["active"])
        self.assertEqual(restarted["summary"]["end_fen"], START)

    def test_conversion_or_missing_mark_stops_execution(self):
        self.m.conversions[self.days[23]] = {"old": A, "new": B}
        with self.assertRaisesRegex(ValueError, "换股"):
            self.simulate(event())
        self.m.conversions.clear()
        self.p.c[23, 0] = 0
        with self.assertRaisesRegex(ValueError, "invalid position"):
            self.simulate(event())

    def test_benchmark_uses_prior_day_exposure(self):
        self.m.index[20:] = 5500
        self.m.index[21:] = 6050
        result = self.simulate(event(), length=2)
        self.assertEqual(result["nav"][0]["matched"], 1)
        self.assertAlmostEqual(
            result["summary"]["same_exposure"], 0.1 * 5_000_000 / (START - 4050)
        )
        self.assertAlmostEqual(result["summary"]["benchmark"], 0.21)


@unittest.skipUnless(
    (DB.exists() or SAVED_DB.exists()) and (DATA / "all/manifest.json").exists(),
    "需要第五阶段公告及行情快照",
)
class FrozenAccounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = history()
        cls.rules = plan()
        cls.full, cls.starts = trials(cls.m, cls.rules)
        cls.groups = before_returns()

    def test_only_complete_calendar_months(self):
        self.assertEqual(
            (self.full.anchor, self.full.last), ("2020-12-31", "2026-12-11")
        )
        self.assertEqual(len(self.starts), 48)
        self.assertEqual(
            (self.starts[0].first, self.starts[-1].last), ("2021-01-04", "2026-11-30")
        )
        for trial in self.starts:
            anchor, last = map(date.fromisoformat, (trial.anchor, trial.last))
            self.assertEqual((last.year - anchor.year, last.month), (2, anchor.month))
            self.assertNotEqual(trial.anchor[:7], trial.first[:7])
            next_session = self.m.days[self.m.panel.t[trial.last] + 1]
            self.assertNotEqual(trial.last[:7], next_session[:7])

    def test_declared_signals_and_opening_marks(self):
        # Guard against inadvertently joining event returns before selecting the 540 candidates.
        rows = self.groups["statistical"]
        signals = schedule(self.m, rows, "A")
        result = replay(self.m, self.rules, self.full, signals, 1)
        self.assertEqual({x["key"] for x in result["trades"]}, {x["key"] for x in rows})
        self.assertEqual(len(result["trades"]), 540)
        self.assertTrue(
            all("windows" not in row and "settlement" not in row for row in rows)
        )
        for x in result["trades"]:
            i = self.m.panel.t[x["entry"]]
            self.assertLessEqual(self.m.days[i - 1], x["notice"])
            self.assertLess(x["notice"], x["entry"])
            self.assertEqual(x["planned_exit"], self.m.days[i + 20])
        # Compare the opening quotes against the respective original panels.
        cols = ["date", "code", "open"]
        panels = [
            pd.read_parquet(DATA / f"{tag}/bars.parquet", columns=cols)
            .set_index(["date", "code"])
            .open
            for tag in ("dev", "all")
        ]
        for order in result["orders"]:
            if order["filled"]:
                d = order["date"]
                self.assertEqual(
                    order["price"], panels[int(d > "2024-12-31")].at[d, order["code"]]
                )
        # Every price-reference jump under a held name should have an entitlement record.
        paid = {(v["date"], v["code"]) for v in result["flows"]}
        for mark in result["positions"]:
            p = self.m.panel
            t = p.t[mark["date"]] + 1
            code = mark["code"]
            if t < len(self.m.days) and p.prev[t, p.j[code]] != mark["price"]:
                self.assertIn((self.m.days[t], code), paid)
        self.assertEqual(sum(x["delta"] for x in result["flows"]), 520)
        self.assertEqual(
            sum(x["gross"] - x["reserve"] for x in result["flows"]), 1_092_319
        )
        self.assertEqual(result["summary"]["end_fen"], 98_128_569)

    def test_ai_account_vs_flat_unscorable_arm(self):
        empty = schedule(self.m, self.groups["analyst"], "C")
        self.assertFalse(empty)
        flat = replay(self.m, self.rules, self.full, empty, 1)
        self.assertFalse(flat["summary"]["active"])
        self.assertIsNone(flat["summary"]["win"])
        chosen = schedule(self.m, self.groups["statistical"], "B")
        for scale, end_fen in ((1, 99_577_447), (2, 98_159_658)):
            with self.subTest(scale=scale):
                result = replay(self.m, self.rules, self.full, chosen, scale)
                self.assertEqual(result["summary"]["closed"], 127)
                self.assertEqual(result["summary"]["end_fen"], end_fen)
                self.assertEqual(
                    end_fen, START + sum(x["pnl_fen"] for x in result["trades"])
                )
