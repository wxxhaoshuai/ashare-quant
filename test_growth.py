"""Synthetic edge cases only. No generated data can enter a research run."""

import copy
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from growth import HERE, cashout, cushion, episode, intraday, minutes, peaks, risk
from growth.analysis import economic_pnl, matched_changes, overlap_checks
from growth.design import load
from growth.exit_report import start_effect
from growth.goals import calendar_trials, profile, summary, track
from growth.inputs import VALUES, check_values
from growth.model import build_labels, extras, fit_schedule
from growth.sizing import prior_close_sell, repeated_sales
from growth.tape import before_cutoff
from growth.trade import exposure
from ledger import Order


class TargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load(HERE / "plan.json")
        cls.goal = cls.plan["goal"]

    def path(self, *fen):
        return profile([f"2020-01-{n:02d}" for n in range(1, len(fen) + 1)], fen, self.goal)

    def test_exact_target_and_exact_drawdown(self):
        result = self.path(10000, 20000, 15000, 20000)
        self.assertTrue(result["hit"])
        self.assertIsNone(result["breach"])
        self.assertEqual(result["drawdown"], 0.25)
        self.assertFalse(self.path(10000, 20000, 14999, 20000)["hit"])

    def test_touch_and_finish_are_different(self):
        result = self.path(10000, 20500, 19999)
        self.assertIsNotNone(result["touch"])
        self.assertFalse(result["doubled"])
        self.assertFalse(result["hit"])

    def test_starting_cash_is_a_peak(self):
        result = self.path(10000, 7400, 20000)
        self.assertEqual(result["peak"], "2020-01-01")
        self.assertEqual(result["trough"], "2020-01-02")
        self.assertTrue(result["doubled"])
        self.assertFalse(result["within"])

    def test_continuous_run_does_not_claim_two_years(self):
        dates = ["2016-12-30", "2019-01-01", "2024-12-31"]
        result = track(dates, [100, 130, 200], self.goal, full=True)
        self.assertNotIn("hit", result)
        self.assertLess(result["cagr"], 0.10)
        self.assertEqual(result["total"], 1.0)

    def test_cash_restart_calendar(self):
        days = pd.bdate_range("2016-12-01", "2024-12-31").strftime("%Y-%m-%d").tolist()
        full, rows = calendar_trials(days, self.plan)
        self.assertEqual((full.anchor, full.last), ("2016-12-30", "2024-12-31"))
        self.assertEqual(len(rows), 73)
        self.assertEqual([r.key for r in rows if r.fixed], ["2017-01", "2019-01", "2021-01", "2023-01"])
        for trial in rows:
            self.assertEqual(
                pd.Period(trial.last, "M").ordinal - pd.Period(trial.anchor, "M").ordinal, 24
            )
            self.assertEqual(days[days.index(trial.anchor) + 1], trial.first)
        dates = [d for d in days if not d.startswith("2019-04")]
        with self.assertRaises(ValueError):
            calendar_trials(dates, self.plan)

    def test_full_drawdown_veto(self):
        rows = [
            dict(
                key=str(i),
                fixed=(i % 24 == 0),
                within=True,
                hit=True,
                doubled=True,
                touch="2020-02-01",
                total=1.08,
                drawdown=0.15,
            )
            for i in range(73)
        ]
        result = summary(rows, {"within": False})
        self.assertEqual(result["hits"], 73)
        self.assertFalse(result["replicated"])
        self.assertFalse(result["all_windows"])

    def test_bad_or_duplicate_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            profile(["2022-05-03", "2022-05-03"], [100, 200], self.goal)
        with self.assertRaises(ValueError):
            self.path(10000, 0, 30000)


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load(HERE / "plan.json")

    def test_maturity_and_fit_freeze(self):
        signal = np.arange(15)
        ends = signal + 3
        y = np.full(15, 0.5)
        y[4] = np.nan
        folds = list(fit_schedule(signal, ends, y, [7, 8, 9, 10, 11, 12], 4, 3))
        self.assertEqual([t for t, _, _ in folds], [7, 11])
        self.assertEqual(folds[0][1].tolist(), [1, 2, 3])
        self.assertEqual(folds[0][2].tolist(), [7, 8, 9, 10])
        self.assertEqual(folds[1][1].tolist(), [6, 7, 8])

    def test_lagged_snapshot_and_price_truncation(self):
        n = 150
        p = SimpleNamespace(c=np.full((n, 3), 1000), factor=np.ones((n, 3)))
        x = pd.DataFrame(
            dict(
                t=[120] * 3,
                j=[0, 1, 2],
                momentum=[0.4, 0.3, 0.2],
                medium=[0.3, 0.4, 0.2],
                volatility=[0.1, 0.2, 0.3],
            )
        )
        vals = {k: np.full((n, 3), 1.0) for k in VALUES}
        vals["peTTM"][100] = [12, 7, -10]
        original = extras(p, x, vals, 20)
        vals["peTTM"][101:, :] = 1e-5
        vals["turn"][121:, :] = 2000
        p.c[121:, :] = 0
        pd.testing.assert_frame_equal(original, extras(p, x, vals, 20))
        self.assertEqual(original.ep.tolist(), [1 / 12, 1 / 7, -0.1])
        vals["peTTM"][100, 1] = 0
        vals["pbMRQ"][100, 2] = -2
        other = extras(p, x, vals, 20)
        self.assertTrue(np.isnan(other.ep.iloc[1]))
        self.assertTrue(np.isnan(other.quality_proxy.iloc[2]))

    def test_path_penalty_and_endpoints(self):
        p = SimpleNamespace(
            days=list(range(64)),
            c=np.full((64, 3), 10000),
            factor=np.ones((64, 3)),
            adj_open=np.full((64, 3), 100.0),
            open_active=np.ones((64, 3), dtype=bool),
        )
        p.adj_open[0] = 50.0
        p.adj_open[20] = 150.0
        p.adj_open[21] = [110, 100, 90]
        p.adj_open[61] = [150, 140, 98]
        p.c[30, 1] = 6500
        x = pd.DataFrame(dict(t=[0, 0, 0, 3], j=[0, 1, 2, 0]))
        result = build_labels(p, x, self.plan["fitting"])
        self.assertAlmostEqual(result.gain.iloc[0], 0.10)
        self.assertEqual(result.rank_end.iloc[0], 21)
        self.assertEqual(result.tail_end.iloc[0], 61)
        self.assertEqual(result.tail_label.iloc[:3].tolist(), [1.0, -1.0, 0.0])
        self.assertTrue(np.isnan(result.tail_label.iloc[-1]))
        p.open_active[21, 0] = False
        new = build_labels(p, x, self.plan["fitting"])
        self.assertTrue(np.isnan(new.rank_label.iloc[0]))

    def test_drawdown_brakes_no_leverage(self):
        cfg = self.plan["exposure"]

        def weight(value, strong=True, breadth=0.7, vol=0.10):
            return exposure("guard", strong, breadth, vol, value, 10000, cfg)

        self.assertEqual(weight(10000), 0.98)
        self.assertEqual(weight(8801), 0.98)
        self.assertEqual(weight(8800), 0.55)
        self.assertEqual(weight(8200), 0.25)
        self.assertEqual(weight(9500, False), 0.50)
        self.assertEqual(weight(9800, False, 0.30), 0.25)
        self.assertAlmostEqual(weight(9900, vol=0.44), 0.5)
        self.assertEqual(exposure("base", False, 0.1, 0.8, 8000, 10000, cfg), 0.49)
        self.assertEqual(exposure("full", False, 0.1, 0.8, 8000, 10000, cfg), 0.98)
        with self.assertRaises(ValueError):
            weight(10001)

    def test_provider_must_match_raw_tape(self):
        z = pd.DataFrame(
            dict(code=["sh.600000"], date=["2020-05-12"], close=[1234], tradestatus=[True])
        )
        raw = z.copy()
        raw["close"] = "12.3400"
        raw["tradestatus"] = "1"
        raw["adjustflag"] = "3"
        for k in VALUES:
            raw[k] = "10"
        outdates = pd.Series({"sh.600000": ""})
        result, info = check_values(raw, z, outdates)
        self.assertEqual((len(result), info["active_rows"]), (1, 1))
        for k, v in [
            ("close", "12.3500"),
            ("code", "x"),
            ("tradestatus", "0"),
            ("adjustflag", "2"),
            ("date", "2020-05-13"),
            ("turn", "-1"),
        ]:
            broken = copy.deepcopy(raw)
            broken[k] = v
            with self.assertRaises(ValueError):
                check_values(broken, z, outdates)


class OpeningRiskTests(unittest.TestCase):
    def test_close_only_can_miss_crossing(self):
        days = ["2020-03-16", "2020-03-17"]
        q = risk.checkpoints(
            100, "2020-03-13", days, [149, 110], [130, 120], [160, 127], [126, 109], [1, 0]
        )
        self.assertEqual(q["peak"], [days[0], "开盘成交前"])
        self.assertEqual(q["first_breach"], [days[1], "开盘成交前"])
        self.assertAlmostEqual(q["drawdown"], 1 - 110 / 150)
        self.assertFalse(q["within"])
        self.assertAlmostEqual(q["upper"], 1 - 109 / 160)

    def test_bound_and_observed_are_separate(self):
        result = risk.checkpoints(100, "2019-01-03", ["2019-01-04"], [75], [91], [110], [71], [0])
        self.assertEqual(result["drawdown"], 0.25)
        self.assertTrue(result["within"])
        self.assertFalse(result["upper_within"])
        self.assertIsNone(result["first_breach"])
        fee = risk.checkpoints(100, "2019-01-03", ["2019-01-04"], [74], [95], [99], [74], [1])
        self.assertEqual(fee["first_breach"], ["2019-01-04", "开盘扣费后"])
        with self.assertRaises(ValueError):
            risk.checkpoints(100, "2019-01-03", ["2019-01-04"], [74], [95], [90], [70], [0])

    def test_peaks_are_recorded_in_fen_and_only_after_freeze(self):
        p = SimpleNamespace(
            j={"a": 0, "b": 1},
            days=["a", "b"],
            o=np.array([[2000, 2100], [1800, 2400]], dtype=np.int32),
        )
        ledger = SimpleNamespace(holdings={"a": 2500000, "b": 200}, pending={"next": 900}, cash=2900)
        self.assertEqual(peaks.before_trading(ledger, p, 0), 5_000_423_800)
        plan = load(HERE / "plan.json")
        for earlier, new in zip(cushion.arms(plan), peaks.arms(plan), strict=True):
            for k in ["signal", "keep", "band", "n", "group"]:
                self.assertEqual(earlier[k], new[k])
        self.assertEqual(sum(len(a) for a in cashout.comparisons(plan).values()), 15)

    def test_daily_balances_include_pending_and_opening_costs(self):
        panel = SimpleNamespace(
            t={"a": 0, "b": 1},
            days=["a", "b"],
            j={"x": 0},
            o=np.array([[0], [15]]),
            c=np.array([[0], [20]]),
            low=np.array([[0], [13]]),
            h=np.array([[0], [21]]),
        )
        row = dict(
            key="trial",
            anchor="a",
            first="b",
            last="b",
            drawdown=0.0,
            within=True,
            start_fen=1000,
            cost_fen=25,
        )
        book = dict(
            nav=[dict(date="b", cash=200, receivable=25, equity=1225)],
            holdings=[dict(date="b", code="x", shares=50)],
            orders=[dict(date="b", commission=10, stamp=0, impact=10, transfer=5)],
        )
        m = SimpleNamespace(panel=panel)
        plan = load(HERE / "plan.json")
        result = risk.one_book(m, plan, row, book)
        self.assertEqual((result["high_fen"], result["low_fen"]), (1000, 975))
        self.assertAlmostEqual(result["drawdown"], 0.025)
        self.assertAlmostEqual(result["upper"], 1 - 875 / 1275)
        book["nav"][0]["cash"] += 1
        with self.assertRaises(ValueError):
            risk.one_book(m, plan, row, book)

    def test_five_minute_clock_and_daily_reconciliation(self):
        clock = minutes.times()
        self.assertEqual(len(clock), 48)
        self.assertEqual([clock[i][8:12] for i in (0, 23, 24, 47)], ["0935", "1130", "1305", "1500"])
        frame = pd.DataFrame(
            dict(
                date=minutes.DAY,
                time=clock,
                code="x",
                open="10.00",
                high="10.20",
                low="9.80",
                close="10.10",
                volume="10",
                adjustflag="3",
            )
        )
        daily = dict(open=1000, high=1020, low=980, close=1010, volume=480)
        tape = minutes.prices(frame, "x", daily)
        self.assertEqual(tape["volume_delta"], 0)
        self.assertTrue((minutes.aggregate({"x": 2}, 50, {"x": tape})["close"] == 2070).all())
        for field, value in [("time", clock[-1]), ("high", "11"), ("adjustflag", "2"), ("code", "y")]:
            broken = frame.copy()
            broken.loc[0, field] = value
            with self.assertRaises(ValueError):
                minutes.prices(broken, "x", daily)

    def test_noncoincident_highs_reduce_conservative_estimate(self):
        d = minutes.DAY
        p = SimpleNamespace(
            t={d: 0, "later": 1},
            j={"x": 0, "y": 1},
            o=np.array([[55, 55], [44, 44]]),
            h=np.array([[60, 60], [45, 45]]),
            low=np.array([[55, 55], [44, 44]]),
            c=np.array([[55, 55], [44, 44]]),
        )
        book = dict(
            nav=[
                dict(date=d, cash=0, receivable=0, equity=110),
                dict(date="later", cash=0, receivable=0, equity=88),
            ],
            holdings=[dict(date=day, code=c, shares=1) for day in [d, "later"] for c in ["x", "y"]],
            orders=[],
        )
        tape = {
            k: dict(hi=np.full(48, 55), lo=np.full(48, 55), close=np.full(48, 55)) for k in ("x", "y")
        }
        tape["x"]["hi"][0] = tape["y"]["hi"][1] = 60
        outcome = minutes.refine(book, p, tape, {"upper": 32 / 120, "drawdown": 0.2}, 100)
        self.assertEqual(outcome["refined_peak_bound_fen"], 115)
        self.assertGreater(outcome["prior_upper"], 0.25)
        self.assertLess(outcome["upper"], 0.25)


class CrossSourceTests(unittest.TestCase):
    def setUp(self):
        self.code = "sh.600036"
        self.one = pd.DataFrame(
            dict(
                symbol="600036",
                exchange="SH",
                timestamp=intraday.clock(),
                open=10.0,
                high=10.0,
                low=10.0,
                close=10.0,
                volume=100,
                turnover=1000.0,
            )
        )
        self.five = pd.DataFrame(
            dict(
                code=self.code,
                date=intraday.DAY,
                time=minutes.times(),
                open="10",
                high="10",
                low="10",
                close="10",
                volume=["600", *(["500"] * 47)],
                amount=["6000", *(["5000"] * 47)],
                adjustflag="3",
            )
        )

    def test_consistent_auction_and_clock(self):
        self.assertTrue(intraday.compare(self.one, self.code, self.five)["comparable"])
        self.assertEqual(self.one.timestamp.iloc[121].strftime("%H:%M"), "13:01")
        self.assertEqual(self.one.timestamp.iloc[0].strftime("%H:%M"), "09:30")
        for col, x in [
            ("symbol", "600035"),
            ("timestamp", self.one.timestamp.iloc[1]),
            ("volume", 99),
            ("high", 9.9),
            ("open", 10.002),
        ]:
            f = self.one.copy()
            f.loc[0, col] = x
            with self.assertRaises(ValueError):
                intraday.compare(f, self.code, self.five)

    def test_day_match_does_not_hide_interval_disagreement(self):
        self.five.loc[0, "high"] = "10.30"
        self.five.loc[1, "volume"] = "400"
        self.five.loc[2, "volume"] = "600"
        r = intraday.compare(self.one, self.code, self.five)
        self.assertFalse(r["comparable"])
        self.assertEqual(r["first_high_diff_fen"], -30)
        self.assertEqual(r["high_delta_fen"], -30)
        self.assertEqual(r["different_volume"], 2)

    def test_threshold_uses_integer_fen_and_distinguishes_observable_low(self):
        day = "2024-01-04"
        p = SimpleNamespace(
            t={day: 0}, j={"x": 0}, low=np.array([[75]]), o=np.array([[76]]), c=np.array([[78]])
        )
        nav = [dict(date=day, cash=0, receivable=0, equity=78)]
        holdings = [dict(date=day, code="x", shares=1)]
        r = dict(
            rows=dict(hi=[105, *[100] * 47], lo=[96] * 48),
            refined_peak_bound_fen=105,
            upper=30 / 105,
            sample_peak_fen=100,
        )
        result = intraday.pending_peak(holdings, nav, p, r)
        self.assertEqual(result["minimum_possible_peak_fen"], 101)
        self.assertEqual(result["sufficient_peak_fen"], 102)
        self.assertEqual(result["possible_interval_end"], ["09:35"])
        nav[0]["equity"] = 72
        with self.assertRaises(ValueError):
            intraday.pending_peak(holdings, nav, p, r)

    def test_unrelated_instrument_and_invalid_ranges(self):
        with self.assertRaises(ValueError):
            intraday.resource("sh.123456")
        for a, b in [(None, 0), (100, 90), (None, intraday.LIMIT + 1)]:
            with self.assertRaises(ValueError):
                intraday.span(self.code, a, b)


class DiagnosticsTests(unittest.TestCase):
    def test_first_exit_signal_closes_common_interval(self):
        early = dict(key="2019-01", anchor="2018-12-28", last="2020-12-31")
        late = dict(key="2020-03", anchor="2020-02-28", last="2022-02-28")
        self.assertIsNone(episode.common_window([early], {}))
        self.assertEqual(episode.common_window([early, late], {}), ("2020-02-28", "2020-12-31"))
        self.assertEqual(
            episode.common_window([early, late], {"2019-01": dict(signal="2020-09-11")}),
            ("2020-02-28", "2020-09-11"),
        )
        self.assertIsNone(episode.common_window([early, late], {"2019-01": dict(signal="2020-02-07")}))

    def test_common_holdings_exclude_cash(self):
        money = np.array([[10000, 11000, 10500], [20000, 22000, 21000]])
        positions = np.array([[[0.5, 0.2, 0], [0.3, 0, 0.1]], [[0.2, 0.3, 0.3], [0.4, 0.3, 0.2]]])
        result = episode.pair_statistics(money, positions)
        self.assertAlmostEqual(result["common_equity"], 0.4)
        self.assertEqual(result["pairs"], 1)
        self.assertAlmostEqual(result["correlation"], 1)
        empty = episode.pair_statistics(np.full_like(money, 100), np.zeros_like(positions))
        self.assertIsNone(empty["correlation"])
        self.assertEqual(empty["common_equity"], 0)
        with self.assertRaises(ValueError):
            episode.pair_statistics(money, np.ones_like(positions))

    def test_only_later_restart_dates_and_common_calendar_span(self):
        rows = []
        for t in pd.period_range("2017-01", "2023-01", freq="M"):
            rows.append(
                dict(
                    key=str(t),
                    hit=True,
                    first=str(t) + "-01",
                    last=str(t + 23) + "-28",
                    total=-0.10 if t.year == 2021 else 0.10,
                )
            )
        v = start_effect(dict(trials=rows), dict(hits=["2019-01", "2020-06"]))
        self.assertEqual(v["intersection"], ["2020-06-01", "2020-12-28"])
        self.assertEqual(v["later_losses"], 12)
        self.assertEqual(v["later_hits"], 0)
        self.assertEqual(v["later_median"], 0.1)
        self.assertIsNone(start_effect(dict(trials=rows), dict(hits=[]))["first"])
        self.assertIsNone(
            start_effect(dict(trials=rows), dict(hits=["2019-01", "2021-01"]))["intersection"]
        )
        with self.assertRaises(ValueError):
            start_effect(dict(trials=rows), dict(hits=["2023-02"]))

    def test_goal_exit_trigger_is_the_first_scheduled_close_at_target(self):
        schedule = pd.DataFrame(
            [
                ("full", "2021-04-02", "2021-04-06", 22000),
                ("2020-01", "2021-04-16", "2021-04-19", 21000),
                ("2020-01", "2021-04-02", "2021-04-06", 19999),
                ("2020-01", "2021-04-09", "2021-04-12", 20000),
                ("2020-02", "2021-04-02", "2021-04-06", 18000),
            ],
            columns=["trial", "signal", "date", "prior_equity"],
        )
        self.assertEqual(cashout.triggers(schedule, 20000), {"2020-01": ("2021-04-09", "2021-04-12")})
        self.assertEqual(cashout.triggers(schedule, 22000), {})
        with self.assertRaises(ValueError):
            cashout.triggers(pd.concat([schedule, schedule]), 20000)
        schedule.loc[0, "date"] = "2021-04-02"
        with self.assertRaises(ValueError):
            cashout.triggers(schedule, 20000)

    def test_nearby_doublings_are_not_separate_episodes(self):
        periods = ["2019-01", "2019-03", "2019-11", "2020-03", "2020-12"]
        self.assertEqual(cashout.disjoint_starts(periods), ["2019-01"])
        self.assertEqual(
            cashout.disjoint_starts(["2021-01", "2023-02", *periods]), ["2019-01", "2021-01", "2023-02"]
        )
        self.assertEqual(cashout.disjoint_starts([]), [])
        with self.assertRaises(ValueError):
            cashout.disjoint_starts(periods + periods)

    def test_exit_diagnostic_includes_every_arm(self):
        plan = load(HERE / "plan.json")
        groups = cashout.groups(plan)
        self.assertEqual(len(groups["accounts"]), 9)
        self.assertEqual(len(groups["cushion"]), 3)
        self.assertEqual(len({r["id"] for arms in groups.values() for r in arms}), 12)

    def test_budget_only_makes_the_uncontrolled_arms_smaller(self):
        plan = load(HERE / "plan.json")
        previous = copy.deepcopy(plan)
        arms = cushion.arms(plan)
        self.assertEqual(plan, previous)
        self.assertEqual([r["signal"] for r in arms], ["price", "rich", "leader"])
        for a, b in zip([r for r in plan["strategies"] if r["risk"] == "full"], arms, strict=True):
            for k in ("signal", "n", "group", "keep", "band"):
                self.assertEqual(a[k], b[k])
            self.assertEqual(b["risk"], "cushion")
        plan["strategies"][0]["risk"] = "full"
        with self.assertRaises(ValueError):
            cushion.arms(plan)

    def test_cushion_policy_at_each_drawdown(self):
        plan = load(HERE / "plan.json")

        def w(value, peak=10000):
            return exposure("cushion", True, 0.5, 0.2, value, peak, plan["exposure"], goal=plan["goal"])

        self.assertEqual(w(10000), 0.98)
        self.assertAlmostEqual(w(9000), 2 / 3)
        self.assertEqual(w(8000), 0.25)
        self.assertEqual(w(16000, 20000), 0.25)
        self.assertGreater(w(7501), 0)
        self.assertEqual(w(7500), 0)
        self.assertEqual(w(7300), 0)
        self.assertEqual(w(75_000_000_000, 100_000_000_000), 0)
        self.assertEqual(w(10000), w(100_000_000, 100_000_000))
        for x in range(7010, 10001, 10):
            self.assertTrue(0 <= w(x - 1) <= w(x) <= 0.98)
        with self.assertRaises(ValueError):
            cushion.limit(100, 100, 1.1, 0.25)

    def test_sell_stress_uses_known_ceiling_and_keeps_residual(self):
        sale = Order("2021-01-08", "2021-01-11", "sh.600000", -3000, 1_200_000)
        revised = prior_close_sell(sale, 1000, 3000)
        self.assertEqual(revised.quantity, -1000)
        self.assertLessEqual(-revised.quantity * 1100, sale.capacity)
        self.assertEqual(sale.quantity, -3000)
        self.assertEqual(prior_close_sell(sale, 50000, 3000).reason, "cap_below_lot")
        buy = Order("2021-01-08", "2021-01-11", "sh.600000", 3000, 1_200_000)
        self.assertEqual(prior_close_sell(buy, 1000, 0), buy)
        odd = Order("2021-01-08", "2021-01-11", "sh.600000", -57, 100_000)
        self.assertEqual(prior_close_sell(odd, 1000, 57), odd)

    def test_sale_rejections_reset_if_a_week_was_skipped(self):
        dates = ["2021-03-01", "2021-03-08", "2021-03-15", "2021-03-22"]
        book = {
            "schedule": [{"date": d} for d in dates],
            "orders": [
                dict(date=dates[i], code="sh.600000", requested=-100, reason="liquidity")
                for i in (0, 2, 3)
            ],
        }
        out = repeated_sales(book)
        self.assertEqual(out["rejected"], 3)
        self.assertEqual(out["longest"], dict(first=dates[2], last=dates[3], weeks=2, code="sh.600000"))

    def test_arrival_observed_without_backdating(self):
        self.assertTrue(before_cutoff("2026-12-14T20:00:00+08:00"))
        self.assertFalse(before_cutoff("2026-12-14T20:00:00.001+08:00"))
        self.assertTrue(before_cutoff("2026-12-14T11:59:59+00:00"))
        with self.assertRaises(ValueError):
            before_cutoff("2026-12-14T11:59:59")

    def test_common_months_not_combined_counts(self):
        def trial(pattern, dd):
            return dict(
                full={"within": dd <= 0.25, "drawdown": dd},
                trials=[
                    dict(key=f"2019-0{i + 1}", hit=flag, fixed=(i == 0))
                    for i, flag in enumerate(pattern)
                ],
            )

        books = dict(
            standard=trial([True, True, False], 0.15),
            double=trial([True, False, True], 0.23),
            prefunded=trial([True, True, True], 0.28),
        )
        r = overlap_checks(books)
        self.assertEqual(r["common"], ["2019-01"])
        self.assertEqual(r["fixed"], ["2019-01"])
        self.assertFalse(r["full_within"])
        self.assertEqual(r["full_max_dd"], 0.28)
        books["double"]["trials"].reverse()
        with self.assertRaises(ValueError):
            overlap_checks(books)

    def test_paired_comparison_requires_identical_dates(self):
        def campaign(key, returns, risks):
            return dict(
                strategy=key,
                summary={"hits": 0},
                full={"cagr": 0.1, "drawdown": 0.24},
                trials=[
                    dict(total=r, drawdown=d, key=str(i))
                    for i, (r, d) in enumerate(zip(returns, risks, strict=True))
                ],
            )

        a = campaign("price", [0.10, 0.20, 0.50], [0.12, 0.18, 0.25])
        b = campaign("rich", [0.11, 0.18, 0.53], [0.08, 0.12, 0.28])
        r = matched_changes(a, b)
        self.assertEqual((r["higher_return"], r["lower_risk"], r["both"]), (2, 2, 1))
        self.assertAlmostEqual(r["median_delta"], 0.01)
        b["trials"].pop()
        with self.assertRaises(ValueError):
            matched_changes(a, b)

    def test_issuer_profit_reconciles_dividend_and_sale_after_conversion(self):
        plan = dict(capital_cny=1000000)
        order = dict(
            code="sh.600005",
            filled=100,
            price=500,
            commission=500,
            transfer=1,
            impact=25,
            stamp=0,
            reason="filled",
        )
        cash = 100000000 - 50000 - 526 + 800 + 56000
        b = dict(
            nav=[dict(equity=cash, date="2017-03-01")],
            orders=[order],
            distributions=[dict(code="sh.600005", gross=1000, reserve=200)],
            holdings=[dict(date="2017-03-01", code="sh.600019", value=56000)],
        )
        result = economic_pnl(b, plan)
        self.assertEqual(result["profit_fen"], 6274)
        self.assertEqual(result["names"], 1)
        b["nav"][0]["equity"] -= 1
        with self.assertRaises(ValueError):
            economic_pnl(b, plan)


if __name__ == "__main__":
    unittest.main()
