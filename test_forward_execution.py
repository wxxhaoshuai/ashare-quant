"""No local service or production account is ever touched by these tests."""

import sqlite3
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from forward import BENCH
from forward.clock_cn import CN, phase, shift, trading, weekly
from forward.execution import _lot, check_quote, control, install, pair, sample, value
from forward.journal import Journal
from forward.prepare import latest_week
from forward.quotes import Quote
from forward.strategy import allowance, policy
from ledger import price_limits

MON = "2026-12-28"
FRI = "2026-12-25"
C = "sh.600001"
T = "sh.688001"


def at(tm, day=MON):
    return datetime.fromisoformat(day + "T" + tm).replace(tzinfo=CN)


def plan(day=FRI):
    cfg = policy()
    cfg.update(profiles=["price", "combined", "defensive"], capital_cny=1000000)
    symbols = [C, T] + [f"sz.{j:06d}" for j in range(1, 30)]
    rows = {}
    for i, c in enumerate(symbols):
        rows[c] = {
            "code": c,
            "industry": str(i % 6),
            "name": "试验股",
            "close": 1000,
            "adv20": 1e9,
            "price": 100 - i,
            "combined": 100 - i,
            "defensive": 100 - i,
        }
    return {
        "signal": day,
        "session": shift(day),
        "policy": cfg,
        "stocks": rows,
        "marks": rows,
        "details": {
            "fit": "2026-12-11",
            "index_close": 400000,
            "index_above_ma120": False,
            "membership_day": "2026-12-21",
            "industry_day": "2026-12-21",
        },
        "credit": {"last": shift(day, -1)},
    }


def quote(c, t, vol=100000, **kw):
    idx = c == BENCH
    px = 400000 if idx else 1000
    lo, hi = price_limits(c, MON, px, False)
    q = Quote(
        c,
        "试验股",
        t.isoformat(),
        px,
        px,
        px - 1,
        px + 1,
        vol,
        vol * px // 100,
        hi,
        lo,
        "sina",
        50000,
        50000,
    )
    return replace(q, **kw)


def batch(t, vol=100000, **kw):
    return {BENCH: quote(BENCH, t, vol), C: quote(C, t, vol, **kw)}


class Calendar(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(shift(FRI), MON)
        self.assertEqual(shift(MON, -1), FRI)
        self.assertEqual(shift("2026-12-31"), "2027-01-04")
        self.assertEqual(shift("2027-02-04"), "2027-02-15")
        self.assertTrue(weekly("2026-12-31"))
        self.assertFalse(trading("2026-12-26"))
        self.assertFalse(trading("2027-05-08"))
        self.assertEqual(phase(at("09:31:10", "2027-02-05")), "closed")
        self.assertEqual(phase(at("09:31:10", "2028-01-03")), "unknown")
        self.assertEqual(latest_week(at("09:15:00")), FRI)
        self.assertEqual(latest_week(at("17:00:00", "2026-12-31")), "2026-12-31")
        self.assertRaises(ValueError, trading, "2028-01-04")
        self.assertRaises(ValueError, phase, datetime(2026, 12, 28, 9, 31))

    def test_session_edges(self):
        for time, stage in [
            ("09:14:59", "pre"),
            ("09:15:00", "auction"),
            ("09:29:59", "auction"),
            ("09:30:00", "am"),
            ("11:29:59", "am"),
            ("11:30:00", "break"),
            ("12:59:59", "break"),
            ("13:00:00", "pm"),
            ("14:56:59", "pm"),
            ("14:57:00", "closing"),
            ("15:00:00", "after"),
        ]:
            self.assertEqual(phase(at(time)), stage)


class Execution(unittest.TestCase):
    def setUp(self):
        self.p = plan()
        self.s = install(None, self.p, at("17:30:00", FRI))
        self.book = self.s["books"]["price"]
        self.cfg = self.s["policy"]
        self.first = at("09:30:03")
        self.second = self.first + timedelta(seconds=10)

    def begin(self):
        self.assertFalse(sample(self.s, self.first, batch(self.first)))

    def buy(self):
        self.begin()
        return sample(self.s, self.second, batch(self.second, 200000))

    def test_target_and_cost(self):
        self.assertEqual(self.book["cap"], 98_000_000)
        self.assertEqual(self.s["books"]["defensive"]["cap"], 49_000_000)
        self.assertEqual(allowance(self.cfg, 80, 100, "price", True), 20)
        self.assertEqual(allowance(self.cfg, 74, 100, "price", True), 0)
        self.assertEqual(len(self.book["orders"]), 20)
        self.assertEqual(self.book["orders"][0]["requested"], 4900)
        trades = self.buy()
        self.assertEqual(len(trades), 3)
        row = trades[0]
        self.assertEqual((row["price"], row["qty"]), (1001, 4900))
        self.assertEqual(
            row["fees"],
            {"commission": 1471, "stamp": 0, "transfer": 49, "impact": 2452},
        )
        self.assertEqual(self.book["equity"], 100_000_000 - 4900 - 3972)
        self.assertEqual(self.book["positions"][C]["locked"], 4900)
        self.assertEqual(self.book["orders"][0]["status"], "filled")
        self.assertFalse(sample(self.s, self.second, batch(self.second, 200000)))
        self.assertTrue(all(b["fills"] == 1 for b in self.s["books"].values()))

    def test_first_date_early_late_refused(self):
        self.assertRaises(ValueError, install, None, self.p, at("13:20:00", FRI))
        self.assertRaises(ValueError, install, None, self.p, at("09:30:00"))
        self.assertFalse(
            sample(self.s, at("10:00:00", "2026-12-26"), batch(self.first))
        )
        self.assertFalse(sample(self.s, at("09:29:59"), batch(at("09:29:59"))))
        self.assertFalse(sample(self.s, at("10:00:00"), batch(at("10:00:00"))))
        self.assertTrue(
            all(order["status"] == "expired" for order in self.book["orders"])
        )
        for tm in (
            "11:30:00",
            "12:00:00",
            "13:00:01",
            "14:56:59",
            "14:57:00",
            "15:00:30",
        ):
            self.assertFalse(sample(self.s, at(tm), batch(at(tm), 200000)))
        self.assertEqual(self.book["cash"], 100_000_000)

    def test_stale_future_foreign_date_or_zero(self):
        for dt in [at("09:30:00"), at("09:31:01"), at("09:31:00", FRI), at("09:29:59")]:
            self.assertTrue(check_quote(quote(C, dt), at("09:31:00"), self.cfg))
        for kw in (
            {"volume": 0},
            {"ask": 999},
            {"ask": 1700},
            {"lower": 0},
            {"prev": -1},
            {"high": 999, "low": 930},
            {"stamp": "broken"},
            {"amount": float("nan")},
        ):
            self.assertTrue(
                check_quote(quote(C, self.first, **kw), self.first, self.cfg)
            )

    def test_blocked_books_and_when_no_index(self):
        changes = [
            {"ask": 0, "ask_size": 0},
            {"ask_size": 0},
            {"last": 1100, "ask": 1100},
            {"name": "*ST试验"},
            {"volume": 90000},
            {"source": "tencent"},
            {"prev": 1010, "upper": 1111, "lower": 909},
            {"stamp": self.first.isoformat()},
            {"stamp": at("09:30:01").isoformat()},
        ]
        for kwargs in changes + [None]:
            s = install(None, self.p, at("17:30:00", FRI))
            sample(s, self.first, batch(self.first))
            quotes = batch(self.second, 200000)
            if kwargs is None:
                del quotes[BENCH]
            else:
                quotes[C] = replace(quotes[C], **kwargs)
            self.assertEqual(sample(s, self.second, quotes), [], kwargs)
            self.assertFalse(s["books"]["price"]["positions"])

    def test_pause_restart_gap_and_switch_rewarm(self):
        self.begin()
        control(self.s, self.first, "pause")
        self.assertFalse(sample(self.s, self.second, batch(self.second, 200000)))
        control(self.s, self.second, "resume")
        for sec, v in [(20, 205000), (90, 550000)]:
            t = self.first + timedelta(seconds=sec)
            self.assertFalse(sample(self.s, t, batch(t, v)))
        t += timedelta(seconds=10)
        self.assertFalse(sample(self.s, t, batch(t, 600000, source="tencent")))
        t += timedelta(seconds=10)
        self.assertTrue(sample(self.s, t, batch(t, 605000, source="tencent")))
        self.assertRaises(ValueError, sample, self.s, self.first, {})

    def test_partial_fills_t1_depth_and_volume(self):
        self.begin()
        fills = sample(self.s, self.second, batch(self.second, 110000, ask_size=450))
        self.assertEqual(fills[0]["qty"], 400)
        self.assertEqual(self.book["orders"][0]["status"], "partial")
        self.assertEqual(fills[0]["fees"]["commission"], 500)
        t = self.second + timedelta(seconds=10)
        q = batch(t, 112000)
        fills = sample(self.s, t, q)
        self.assertEqual(fills[0]["qty"], 100)
        self.assertEqual(self.book["positions"][C]["locked"], 500)
        sale = {
            "code": C,
            "side": "sell",
            "capacity": 10000000,
            "requested": 500,
            "filled": 0,
            "value": 0,
        }
        self.assertIn("T+1", _lot(sale, q[C], self.book, self.cfg, 1000)[2])
        self.assertFalse(sample(self.s, t, q))
        self.assertFalse(sample(self.s, at("15:05:00"), batch(at("15:00:05"), 180000)))
        self.assertEqual(self.s["daily_close"], MON)
        Tue = at("09:35:00", "2026-12-29")
        self.assertFalse(sample(self.s, Tue, batch(Tue)))
        self.assertEqual(self.book["positions"][C]["locked"], 0)
        self.assertEqual(
            _lot(sale, quote(C, Tue), self.book, self.cfg, 1000)[:2], (500, 999)
        )
        self.assertEqual(pair(None, q[C], self.cfg)[0], 0)

    def test_missing_held_mark_and_corporate_gap(self):
        self.buy()
        t = self.second + timedelta(seconds=10)
        sample(self.s, t, {BENCH: quote(BENCH, t)})
        self.assertFalse(self.book["ready"])
        self.assertEqual(self.book["positions"][C]["mark"], 1000)
        close = at("15:01:00")
        sample(self.s, close, batch(close, 300000))
        t2 = at("09:45:00", "2026-12-29")
        sample(self.s, t2, batch(t2, prev=1010, upper=1111, lower=909))
        self.assertTrue(self.s["holds"][C])
        self.assertFalse(self.book["ready"])

    def test_index_slower_than_stocks_and_wrong_previous_close(self):
        self.begin()
        qs = batch(self.second, 180000)
        qs[BENCH] = quote(BENCH, self.first)
        self.assertFalse(sample(self.s, self.second, qs))
        t = self.second + timedelta(seconds=10)
        self.assertEqual(len(sample(self.s, t, batch(t, 260000))), 3)
        s = install(None, self.p, at("17:30:00", FRI))
        sample(s, self.first, batch(self.first))
        qs = batch(self.second, 200000)
        qs[BENCH] = replace(qs[BENCH], prev=12345, last=12345)
        self.assertFalse(sample(s, self.second, qs))
        self.assertIn(BENCH, s["bad"])
        self.assertFalse(sample(s, t, batch(t, 320000)))

    def test_volume_reset_on_switch_does_not_reuse_turnover(self):
        self.begin()
        self.assertTrue(sample(self.s, self.second, batch(self.second, 103000)))
        t = self.second
        for vol in (1000, 103000):
            t += timedelta(seconds=10)
            self.assertFalse(sample(self.s, t, batch(t, vol, source="tencent")))
        t += timedelta(seconds=10)
        self.assertTrue(sample(self.s, t, batch(t, 303000, source="tencent")))

    def test_breach_latches(self):
        b = self.book
        b["peak"] = 140000000
        value(b, self.first.isoformat(), self.s["start"])
        self.assertTrue(b["breached"])
        self.assertGreater(b["max_dd"], 0.25)
        fills = self.buy()
        self.assertNotIn("price", [o["arm"] for o in fills])
        self.assertFalse(b["positions"])


class JournalAudit(unittest.TestCase):
    def test_restart_replay_and_corruption(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            db = Journal(path, create=True)
            p = plan()
            start = at("18:00:00", FRI)
            db.append("install", p, when=start)
            db.append("install", p, when=start)
            self.assertEqual(db.verify()["events"], 1)
            t = at("09:30:01")
            db.tick(batch(t), when=t)
            db = Journal(path)
            db.append("restart", when=t)
            t += timedelta(seconds=10)
            self.assertFalse(db.tick(batch(t, 200000), when=t)[1])
            t += timedelta(seconds=10)
            trades = db.tick(batch(t, 300000), when=t)[1]
            self.assertEqual(len(trades), 3)
            self.assertEqual(db.verify()["fills"], 3)
            self.assertEqual(db.plan(), p)
            seq = db.overview()["seq"]
            self.assertRaises(ValueError, db.tick, batch(t), when=t, expected="wrong")
            self.assertEqual(db.overview()["seq"], seq)
            with sqlite3.connect(path) as con:
                con.execute("UPDATE fills SET detail='{}' WHERE part=0")
            con.close()
            self.assertRaises(ValueError, db.verify)
