"""Unit and regression tests. Synthetic fixtures are restricted to tests."""

import json
import unittest
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import numpy as np
import pandas as pd

from backtest import select
from corporate import normalize
from features import (
    CONFIG,
    Panel,
    alpha158,
    blocks,
    causal_adjustments,
    forward_label,
    weekly_indices,
)
from ingest import DATA, RAW
from ledger import Action, Bar, Ledger, Order, charges, price_limits, tradable_qty
from membership import MembershipReplay
from reconcile import verify
from signals import training_indices

CFG = json.loads(CONFIG.read_bytes())
C = "sh.600000"
FIRST = "2021-06-11"
NEXT = "2021-06-15"


class Timeline(unittest.TestCase):
    def test_holiday_calendar(self):
        days = ["2021-06-10", "2021-06-11", "2021-06-15", "2021-06-18", "2021-06-21"]
        self.assertEqual(weekly_indices(days), [1, 3])
        self.assertEqual(weekly_indices(["2023-12-29", "2024-01-02"]), [0])

    def test_universe_switch(self):
        old = [f"sh.{i:06d}" for i in range(600000, 600300)]
        args = dict(
            base_session=date(2021, 6, 11),
            effective_session=date(2021, 6, 15),
            published_on=date(2021, 5, 28),
            base=old,
            removed=[C],
            added=["sz.000001"],
        )
        u = MembershipReplay.from_change(**args)
        one, two = args["base_session"], args["effective_session"]
        self.assertIn(C, u.for_session(one, known_by=one))
        self.assertNotIn(C, u.for_session(two, known_by=one))
        with self.assertRaises(ValueError):
            MembershipReplay.from_change(**dict(args, published_on=one)).for_session(two, known_by=one)
        for change in [dict(added=[old[1]]), dict(removed=["sh.600999"]), dict(base=old[:-1])]:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                MembershipReplay.from_change(**dict(args, **change))

    def test_label_5_intervals_ex_date_and_maturity(self):
        raw = np.array([90, 100, 101, 102, 52, 53, 55, 60, 62], dtype=float).reshape(-1, 1)
        prev = np.array([90, 90, 100, 101, 51, 52, 53, 55, 60], dtype=float).reshape(-1, 1)
        opened = raw * causal_adjustments(raw, prev)
        active = raw > 0
        label = forward_label(opened, active, np.array([0]), np.array([0]))
        self.assertAlmostEqual(label[0], 0.10)
        active[6, 0] = False
        self.assertTrue(np.isnan(forward_label(opened, active, np.array([0]), np.array([0]))[0]))
        idx = training_indices(
            12,
            np.array([0, 5, 6, 7, 12]),
            np.array([6, 11, 12, 13, 18]),
            np.array([0, 0.1, 0.2, 1, 2]),
            2,
        )
        self.assertEqual(idx.tolist(), [1, 2])

    def test_future_changes_do_not_revise_features(self):
        ds = pd.bdate_range("2018-01-01", periods=150).strftime("%Y-%m-%d").tolist()
        s = np.arange(150, dtype=int) + 1000
        df = pd.DataFrame(
            dict(
                date=ds,
                code=C,
                open=s - 1,
                high=s + 2,
                low=s - 2,
                close=s,
                preclose=s - 1,
                volume=5000000,
                amount=s * 50000,
                isST=False,
                tradestatus=True,
            )
        )
        p = Panel(df, ds)
        df.loc[130:, ["close", "open", "high", "preclose", "volume", "amount"]] *= 3
        p2 = Panel(df, ds)
        t, j = np.array([129]), np.array([0])
        a, b = blocks(p, t, j), blocks(p2, t, j)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        self.assertEqual(len(a.columns) - 5, 158)
        self.assertAlmostEqual(a.ROC5[0], 1124 / 1129, 6)
        self.assertAlmostEqual(a.MA5[0], 1127 / 1129, 6)
        self.assertAlmostEqual(a.RANK10[0], 1)
        self.assertAlmostEqual(a.RSQR20[0], 1)
        self.assertAlmostEqual(a.VWAP0[0], 1)
        self.assertAlmostEqual(a.KMID[0], 1 / 1128, 6)
        self.assertAlmostEqual(a.BETA60[0], 1 / 1129, 6)

    def test_sparse_and_constant_windows(self):
        z = np.ones((3, 61))
        x = alpha158(z, z, z, z, z, z)
        self.assertEqual(x.shape, (3, 158))
        self.assertTrue(x.RSQR60.isna().all())
        self.assertAlmostEqual(x.RANK5[0], 0.6, 6)
        self.assertFalse(np.isinf(x.to_numpy()).any())
        with self.assertRaises(ValueError):
            alpha158(*([np.ones((2, 60))] * 6))


class Exchange(unittest.TestCase):
    def test_fee_calendar(self):
        self.assertEqual(charges("2021-06-15", 1168000, True, CFG).total, 2275)
        self.assertEqual(charges("2022-04-28", 1000000, False, CFG).transfer, 20)
        self.assertEqual(charges("2022-04-29", 1000000, False, CFG).transfer, 10)
        self.assertEqual(charges("2023-08-25", 1000000, True, CFG).stamp, 1000)
        self.assertEqual(charges("2023-08-28", 1000000, True, CFG).stamp, 500)
        self.assertEqual(charges("2023-08-28", 1000000, False, CFG).stamp, 0)
        self.assertEqual(charges(NEXT, 2675000, False, CFG).commission, 803)
        self.assertEqual(charges(NEXT, 2675000, False, CFG, 2).total, 4390)

    def test_board_rules(self):
        self.assertEqual(price_limits(C, NEXT, 1005, False), (905, 1106))
        self.assertEqual(price_limits(C, NEXT, 1000, True), (950, 1050))
        self.assertEqual(price_limits(C, "2026-07-06", 1000, True), (900, 1100))
        self.assertEqual(price_limits("sz.300001", "2020-08-21", 1000, False)[1], 1100)
        self.assertEqual(price_limits("sz.300001", "2020-08-24", 1000, False)[1], 1200)
        self.assertEqual(price_limits("sh.688111", NEXT, 1000, True)[1], 1200)
        self.assertEqual(tradable_qty(C, 178), 100)
        self.assertEqual(tradable_qty(C, 78, 78), 78)
        self.assertEqual(tradable_qty("sh.688111", 199), 0)
        self.assertEqual(tradable_qty("sh.688111", 201), 201)

    def test_rejections_no_money(self):
        good = Bar(1000, 1000, True, False)
        for quantity, bar, cap, why in [
            (100, replace(good, active=False), 10**9, "suspended"),
            (100, replace(good, opening=1100), 10**9, "limit_up"),
            (-100, replace(good, opening=900), 10**9, "limit_down"),
            (100, replace(good, st=True), 10**9, "risk_warning"),
            (90, good, 10**9, "invalid_lot"),
            (-100, good, 10**9, "unavailable_shares"),
            (100, good, 10, "liquidity"),
            (200000, good, 10**9, "cash"),
        ]:
            acct = Ledger(CFG)
            acct.begin(NEXT)
            old = acct.cash
            out = acct.trade(Order(FIRST, NEXT, C, quantity, cap), bar)
            self.assertEqual(out["reason"], why)
            self.assertEqual(acct.cash, old)
            self.assertFalse(acct.holdings)
            acct.close({})

    def test_tplus1_and_duplicate(self):
        acct = Ledger(CFG)
        acct.begin(NEXT)
        order = Order(FIRST, NEXT, C, 100, 10**9)
        bar = Bar(1000, 1000, True, False)
        acct.trade(order, bar)
        self.assertEqual(acct.sellable(C), 0)
        with self.assertRaises(ValueError):
            acct.trade(order, bar)
        acct.close({C: 1000})
        acct.begin("2021-06-16")
        self.assertEqual(acct.sellable(C), 100)
        acct.trade(Order(NEXT, "2021-06-16", C, -100, 10**9), bar)
        acct.close({})
        self.assertFalse(acct.holdings)
        verify(acct.nav, acct.orders, acct.flows, acct.positions, CFG)
        acct.orders[0]["commission"] += 1
        with self.assertRaises(ValueError):
            verify(acct.nav, acct.orders, acct.flows, acct.positions, CFG)

    def test_cash_prefunding(self):
        for conservative, expected in [(True, 0), (False, 100)]:
            a = Ledger(CFG, prefunded=conservative)
            a.holdings[C] = 200
            a.cash = 0
            a.begin(NEXT)
            a.trade(Order(FIRST, NEXT, C, -200, 10**9), Bar(1000, 1000, True, False))
            row = a.trade(Order(FIRST, NEXT, "sh.600036", 100, 10**9), Bar(1000, 1000, True, False))
            self.assertEqual(row["filled"], expected)

    def test_record_payment_and_stock_locks(self):
        a = Ledger(CFG)
        a.day = "2019-06-10"
        a.holdings[C] = 100
        start = a.cash
        ex = Action(C, a.day, "2019-06-11", "2019-06-12", "2019-06-13", D(".35"), D(0), D(".2"))
        a.begin(ex.ex, [ex])
        self.assertEqual(a.sellable(C), 100)
        self.assertEqual(a.holdings[C], 120)
        self.assertEqual(a.flows[0]["gross"], 3500)
        self.assertEqual(a.flows[0]["reserve"], 700)
        a.close({C: 1000})
        self.assertEqual(a.nav[-1]["receivable"], 2800)
        self.assertEqual(a.cash, start)
        a.begin("2019-06-12")
        a.close({C: 1000})
        self.assertEqual(a.cash, start + 2800)
        self.assertEqual(a.sellable(C), 100)
        a.begin("2019-06-13")
        self.assertEqual(a.sellable(C), 120)

    def test_spdb_no_double_count(self):
        a = Ledger(dict(CFG, dividend_reserve=0))
        a.day = "2019-06-10"
        a.holdings[C] = 100
        start = a.cash + 100 * 1161
        ex = Action(C, a.day, "2019-06-11", "2019-06-11", "", D(".35"), D(0), D(0))
        a.begin(ex.ex, [ex])
        self.assertEqual(a.close({C: 1126}), start)
        self.assertEqual(a.holdings[C], 100)
        self.assertEqual(a.flows[0]["gross"], 3500)

    def test_duplicates_and_disagreements(self):
        a = dict(
            code=C,
            dividOperateDate=NEXT,
            dividPayDate=NEXT,
            dividRegistDate=FIRST,
            dividCashPsBeforeTax=".35",
            dividStocksPs="",
            dividReserveToStockPs="",
            dividStockMarketDate="",
            dividCashStock="10派3.5",
        )
        self.assertEqual(normalize([a, dict(a, dividCashPsBeforeTax="")])[0].cash, D(".35"))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            normalize([a, dict(a, dividCashPsBeforeTax=".55")])

    def test_industry_and_rank_buffer(self):
        names = [f"sz.{i:06d}" for i in range(1, 51)]
        z = pd.DataFrame(
            dict(
                code=names,
                industry=[f"I{i // 5}" for i in range(50)],
                alpha=range(50, 0, -1),
                buffered=range(50, 0, -1),
            )
        )
        picks = select(z, "alpha", {}, CFG)
        self.assertEqual(len(picks), 20)
        self.assertNotIn(names[4], picks)
        self.assertEqual(select(z, "buffered", {names[-1]: 100}, CFG)[0], names[-1])


@unittest.skipUnless(
    (DATA / "universe.json").exists() and (RAW / "actions" / "sh.600031_2021.parquet").exists(),
    "real data cache required",
)
class RealCases(unittest.TestCase):
    def test_hand_case(self):
        from walkthrough import run

        self.assertEqual(run()["reconciliation"]["final_equity_fen"], 10003212)


if __name__ == "__main__":
    unittest.main()
