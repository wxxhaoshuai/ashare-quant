"""Disposable ledgers and synthetic quotes only. Never run a service or network reader."""

import sqlite3
import unittest
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from forward import BENCH
from forward.drill import fake_batch
from forward.feed import read_live
from forward.journal import Journal
from forward.watch import Engine
from p0.continuity import CheckpointEngine
from test_forward_execution import FRI, C, at, plan


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for module in ("forward.journal", "forward.watch"):
            self.enterContext(patch(module + ".LIVE_DB", self.root / "unused.sqlite3"))
        self.now = at("23:59:59", "2026-12-27")
        self.calls = []
        self.mode = {}
        self.db, self.engine = self.create(CheckpointEngine)

    def create(self, cls):
        db = Journal(self.root / (cls.__name__ + ".sqlite3"), create=True)
        initial, _ = db.append("install", plan(), when=at("17:00:00", FRI))

        def simulated(symbols, timeout, provider):
            self.calls.append((provider, tuple(symbols)))
            mode = self.mode.get(provider)
            if mode == "missing":
                return {}, ["人工断线"]
            t = self.now
            volume = (int((t - at("09:30:00")).total_seconds()) + 1) * 200_000
            if mode == "stale":
                t -= timedelta(seconds=30)
            batch = fake_batch(initial, t, volume=volume, source=provider)
            if mode in ("wrong", "tolerance"):
                index = batch[BENCH]
                delta = 2 if mode == "wrong" else 1
                batch[BENCH] = replace(index, prev=index.prev + delta)
            if mode == "stock":
                q = batch[C]
                batch[C] = replace(
                    q, prev=q.prev + 10, upper=q.upper + 11, lower=q.lower + 9
                )
            return {c: batch[c] for c in symbols}, []

        engine = cls(
            db, clock=lambda: self.now, fetcher=partial(read_live, get=simulated)
        )
        engine.start()
        return db, engine

    def tick(self, sec, *, other=None):
        self.now = at("09:30:00") + timedelta(seconds=sec)
        return (other or self.engine).step()

    def test_overnight_and_normal_poll_exactly_match_original(self):
        original, engine = self.create(Engine)
        for sec in (-1, 0, 10, 20, 1800):
            self.tick(sec)
            self.tick(sec, other=engine)
            self.assertEqual(self.db.head(), original.head())
            self.assertEqual(self.engine.preferred, engine.preferred)
        self.assertEqual(len(self.calls), 8)
        self.assertTrue(self.db.verify()["fills"])

    def test_fresh_but_wrong_index_recovers_only_after_rewarming(self):
        self.mode["tencent"] = "wrong"
        self.tick(0)
        state = self.db.state()
        self.assertFalse(state["benchmark_ok"])
        self.assertEqual(state["bad"][BENCH], "指数前收与已核验收盘不一致")
        self.assertEqual(state["previous"], {})
        self.assertEqual(self.engine.preferred, "sina")
        self.assertEqual(self.engine.backoff, 1)
        self.assertEqual(len(self.calls), 1)
        self.tick(10)
        self.assertTrue(self.db.state()["benchmark_ok"])
        self.assertEqual(self.db.verify()["fills"], 0)
        self.tick(20)
        self.assertGreater(self.db.verify()["fills"], 0)
        self.assertEqual(self.db.head()[0], 4)
        self.assertEqual([c for c, _ in self.calls], ["tencent", "sina", "sina"])
        original, engine = self.create(Engine)
        for sec in (0, 10, 20):
            self.tick(sec, other=engine)
        self.assertFalse(original.verify()["fills"])
        self.assertEqual(engine.preferred, "tencent")

    def test_both_wrong_no_bypass_or_extra_polls(self):
        self.mode.update(tencent="wrong", sina="wrong")
        for n, sec in enumerate([0, 10, 20, 40, 80]):
            with patch("forward.watch.time", SimpleNamespace(monotonic=lambda: 0.0)):
                delay = self.tick(sec)
            self.assertEqual(self.engine.backoff, min(4, n + 1))
            self.assertEqual(delay, [10, 10, 20, 40, 40][n])
            self.assertFalse(self.db.state()["benchmark_ok"])
            self.assertEqual(self.db.state()["previous"], {})
        self.assertEqual(
            [c for c, _ in self.calls],
            ["tencent", "sina", "tencent", "sina", "tencent"],
        )
        self.assertEqual(self.db.verify()["fills"], 0)

    def test_stale_quotes_and_existing_fallback(self):
        self.mode.update(tencent="stale", sina="stale")
        self.tick(60)
        self.assertEqual(self.db.state()["bad"][BENCH], "报价超时")
        self.assertEqual(self.engine.preferred, "tencent")
        self.mode.pop("sina")
        self.tick(70)
        self.assertEqual(self.engine.preferred, "sina")
        self.assertFalse(self.db.verify()["fills"])
        self.tick(80)
        self.assertTrue(self.db.verify()["fills"])
        self.assertEqual(
            [c for c, _ in self.calls], ["tencent", "sina", "tencent", "sina", "sina"]
        )

    def test_failed_source_was_already_the_backup(self):
        self.mode.update(tencent="missing", sina="wrong")
        self.tick(0)
        self.assertEqual(self.engine.health()["issue"], "指数前收与已核验收盘不一致")
        self.assertEqual(self.engine.preferred, "tencent")
        self.mode.clear()
        self.tick(10)
        self.assertFalse(self.db.verify()["fills"])
        self.tick(20)
        self.assertTrue(self.db.verify()["fills"])
        self.assertEqual(
            [c for c, _ in self.calls], ["tencent", "sina", "tencent", "tencent"]
        )

    def test_within_tolerance_unaffected(self):
        self.mode["tencent"] = "tolerance"
        for sec in (0, 10):
            self.tick(sec)
        self.assertEqual(self.engine.preferred, "tencent")
        self.assertTrue(self.db.verify()["fills"])

    def test_stock_reference_error_remains_local(self):
        self.mode["tencent"] = "stock"
        with patch.object(self.db, "snapshot", side_effect=AssertionError):
            for sec in (0, 10):
                self.tick(sec)
        state = self.db.state()
        self.assertIn(C, state["bad"])
        self.assertTrue(state["benchmark_ok"])
        self.assertEqual(self.engine.preferred, "tencent")
        self.assertTrue(self.db.verify()["fills"])
        self.assertFalse(any(f["code"] == C for f in self.db.records("fills")))

    def test_read_error_then_idle_step_never_reuses_an_old_failure(self):
        self.mode["tencent"] = "wrong"
        with patch.object(self.db, "snapshot", side_effect=sqlite3.OperationalError):
            self.tick(0)
        self.assertEqual(self.engine.preferred, "tencent")
        with patch.object(self.db, "snapshot", side_effect=AssertionError):
            self.now = at("11:35:00")
            self.engine.step()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.engine.preferred, "tencent")

    def test_intervening_control_discards_evidence(self):
        self.mode["tencent"] = "wrong"
        snapshot = self.db.snapshot

        def after_pause():
            self.engine.control("pause", self.db.state()["key"])
            return snapshot()

        with patch.object(self.db, "snapshot", side_effect=after_pause):
            self.tick(0)
        self.assertTrue(self.db.state()["paused"])
        self.assertEqual(self.engine.preferred, "tencent")
        self.assertFalse(self.db.verify()["fills"])

    def test_after_cutoff_no_recovery_fills(self):
        self.mode["tencent"] = "wrong"
        for sec in (1780, 1790, 1800, 1810):
            self.tick(sec)
        self.assertFalse(self.db.verify()["fills"])
        self.assertTrue(
            all(
                order["status"] == "expired"
                for b in self.db.state()["books"].values()
                for order in b["orders"]
            )
        )


if __name__ == "__main__":
    unittest.main()
