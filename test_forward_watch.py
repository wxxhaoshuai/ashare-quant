"""Offline tests use a disposable journal, deterministic clock and no live HTTP requests."""

import csv
import io
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from forward import BENCH
from forward.drill import fake_batch
from forward.feed import read_live
from forward.journal import Journal
from forward.report import csv_chunks, overview
from forward.server import exclusive
from forward.watch import Engine
from test_forward_execution import FRI, MON, C, at, plan, quote


class Poller(unittest.TestCase):
    def setUp(self):
        self.x = at("17:00:00", FRI)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Journal(Path(tmp.name) / "private.sqlite3", create=True)
        self.p = plan()
        self.p["credit"].update(available=False)
        self.db.append("install", self.p, when=self.x)
        self.calls = 0
        self.engine = Engine(self.db, clock=lambda: self.x, fetcher=self.read)
        self.engine.start()

    def read(self, symbols, cfg, *, clock, preferred):
        self.calls += 1
        s = self.db.state()
        self.assertEqual(s["symbols"], symbols)
        return fake_batch(s, clock(), volume=200_000 * self.calls, source=preferred), []

    def tick(self, t, day=MON):
        self.x = at(t, day)
        return self.engine.step()

    def test_wait_closed_and_every_non_continuous_segment(self):
        self.tick("16:00:00", "2026-12-26")
        self.tick("09:29:59")
        self.assertEqual(self.db.verify()["events"], 1)
        self.assertEqual(self.calls, 0)
        self.tick("09:30:01")
        self.assertEqual(self.db.verify()["fills"], 0)
        self.tick("09:30:11")
        n = self.db.verify()["fills"]
        self.assertGreater(n, 0)
        for t in ("11:30:00", "12:59:58", "14:57:00", "14:59:59"):
            self.tick(t)
        self.assertEqual(self.calls, 2)
        self.tick("15:00:03")
        self.tick("15:04:01")
        self.assertEqual(self.calls, 3)
        self.assertEqual(self.db.verify()["fills"], n)
        self.assertEqual(self.db.state()["daily_close"], MON)

    def test_offline_then_recovery_needs_two_ticks(self):
        self.engine.fetcher = lambda *a, **kw: (_ for _ in ()).throw(TimeoutError())
        for k in range(5):
            gap = self.tick(f"09:3{k}:01")
        self.assertGreater(gap, 30)
        self.assertTrue(self.engine.health()["issue"])
        self.engine.fetcher = self.read
        self.tick("09:36:01")
        self.assertFalse(self.db.verify()["fills"])
        self.tick("09:36:11")
        self.assertTrue(self.db.verify()["fills"])

    def test_discard_inflight_after_control(self):
        self.tick("09:30:01")

        def interrupt(*args, **kwargs):
            row = self.read(*args, **kwargs)
            key = self.db.state()["key"]
            self.engine.control("pause", key)
            self.engine.control("resume", key)
            return row

        self.engine.fetcher = interrupt
        self.tick("09:30:11")
        self.assertEqual(self.db.state()["samples"], 1)
        self.engine.fetcher = self.read
        self.tick("09:30:21")
        self.assertFalse(self.db.verify()["fills"])
        self.tick("09:30:31")
        self.assertTrue(self.db.verify()["fills"])

    def test_late_start_and_no_rewind(self):
        self.x = at("12:00:00")
        self.engine.start()
        self.assertTrue(
            all(
                o["status"] == "expired"
                for b in self.db.state()["books"].values()
                for o in b["orders"]
            )
        )
        self.tick("13:01:00")
        self.tick("13:01:10")
        self.assertFalse(self.db.verify()["fills"])
        self.x = at("09:30:01")
        self.assertRaises(ValueError, self.engine.start)

    def test_discard_reply_across_session_end(self):
        self.tick("09:30:01")

        def cross(*a, **kw):
            row = self.read(*a, **kw)
            self.x = at("11:30:00")
            return row

        self.engine.fetcher = cross
        self.tick("11:29:59")
        self.assertEqual(self.db.state()["samples"], 1)
        self.assertFalse(self.db.verify()["fills"])

    def test_exports_and_snapshot_do_not_modify_book(self):
        self.tick("09:30:01")
        self.tick("09:30:11")
        seq, head = self.db.head()
        with patch("forward.report.last_probe", return_value=None):
            view = overview(self.db, engine=self.engine)
        self.assertNotIn("previous", view["state"])
        self.assertNotIn("token", view)
        self.assertEqual(
            list(overview(self.db, engine=self.engine, known=head)), ["meta"]
        )

        def rows(kind):
            b = b"".join(csv_chunks(self.db, kind))
            self.assertTrue(b.startswith(b"\xef\xbb\xbf"))
            data = list(csv.reader(io.StringIO(b.decode("utf-8-sig"))))
            self.assertEqual(len({len(r) for r in data}), 1)
            return data

        self.assertEqual(len(rows("fills")), 1 + self.db.verify()["fills"])
        self.assertEqual(len(rows("nav")), 7)
        self.assertEqual(len(rows("events")), 1 + seq)
        self.assertEqual(len(rows("orders")), 61)
        self.assertEqual(len(rows("positions")), 61)
        self.assertEqual((seq, head), self.db.head())

    def test_new_volume_only_for_distinct_same_source_quotes(self):
        self.tick("09:30:01")
        self.assertFalse(self.db.overview()["deltas"])
        self.tick("09:30:11")
        row = self.db.overview()["deltas"][C]
        self.assertEqual(row, {"seconds": 10, "delta": 0, "amount": 2_000_000})
        self.engine.preferred = "sina"
        self.tick("09:30:21")
        self.assertFalse(self.db.overview()["deltas"])
        self.tick("09:31:40")
        self.assertFalse(self.db.overview()["deltas"])
        self.engine.control("pause", self.db.state()["key"])
        self.assertFalse(self.db.overview()["deltas"])
        self.assertEqual(
            len(
                list(
                    csv.reader(
                        io.StringIO(
                            b"".join(csv_chunks(self.db, "market")).decode("utf-8-sig")
                        )
                    )
                )
            ),
            22,
        )

    def test_trade_day_metrics(self):
        from forward.metrics import describe

        self.tick("09:30:02")
        self.tick("09:30:12")
        d = describe(self.db.state())
        self.assertEqual(d["opening"]["rounds"], 2)
        self.assertEqual(d["opening"]["p95"], 0)
        self.assertEqual(d["opening"]["ratio"], 1)
        self.assertEqual(d["opening"]["longest_gap"], 10)
        # The last order does not fit after its ask rises above the planned close.
        self.assertAlmostEqual(d["books"]["price"]["completion"], 97900 / 98000)
        self.assertTrue(self.db.state()["books"]["price"]["cash"] > 0)
        self.tick("15:02:03")
        self.tick("09:30:14", "2026-12-29")
        self.tick("15:01:04", "2026-12-29")
        s = self.db.state()
        self.assertEqual(len(s["closes"]), 2)
        self.assertEqual(s["closes"][1]["books"]["combined"]["change"], 0)
        self.assertEqual(s["closes"][1]["books"]["combined"]["fees"], 0)
        self.assertLess(s["closes"][0]["books"]["combined"]["change"], 0)
        self.assertEqual(describe(s)["books"]["combined"]["rate"], 0)
        self.assertEqual(
            len(
                list(
                    csv.reader(
                        io.StringIO(
                            b"".join(csv_chunks(self.db, "daily")).decode("utf-8-sig")
                        )
                    )
                )
            ),
            7,
        )
        self.assertEqual(self.db.verify()["points"], 15)

    def test_stable_view_during_writes(self):
        with self.db.snapshot() as fixed:
            h = fixed.head()
            self.tick("09:30:10")
            self.assertEqual(fixed.head(), h)
            self.assertNotEqual(self.db.head(), h)
            self.assertFalse(fixed.state()["samples"])
            self.assertEqual(len(list(fixed.records("nav"))), 0)
            self.assertRaises(ValueError, fixed.append, "pause", when=self.x)

    def test_local_lock(self):
        with exclusive(self.db), self.assertRaises(ValueError), exclusive(self.db):
            self.fail("第二个进程不得同时撮合")
        with exclusive(self.db):
            self.assertEqual(self.db.verify()["plans"], 1)

    def test_only_fallback_for_stale_or_missing(self):
        t = at("09:35:00")
        calls = []

        def fetch(symbols, timeout, provider):
            calls.append((provider, symbols))
            if provider == "tencent":
                return {
                    BENCH: replace(quote(BENCH, t), source="tencent"),
                    C: quote(C, at("09:32:00")),
                }, []
            return {C: quote(C, t)}, []

        qs, _ = read_live([C, BENCH], self.p["policy"], clock=lambda: t, get=fetch)
        self.assertEqual(qs[C].source, "sina")
        self.assertEqual(qs[BENCH].source, "tencent")
        self.assertEqual(calls[-1], ("sina", [C]))
        result, _ = read_live(
            [C], self.p["policy"], clock=lambda: at("11:53:00"), get=fetch
        )
        self.assertFalse(result)
        self.assertEqual(len(calls), 2)
