"""A missed close must be recoverable without changing intraday history."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from forward import BENCH
from forward.journal import Journal
from test_forward_execution import FRI, MON, C, at, batch, plan

TUE = "2026-12-29"


def confirmed(day=MON, prev=1000, last=1000):
    return {
        "source": "BaoStock/daily",
        "sha256": "a" * 64,
        "day": day,
        "prices": {
            BENCH: {"prev": 400000, "last": 400000},
            C: {"prev": prev, "last": last},
        },
    }


class Recover(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = db = Journal(Path(tmp.name) / "test.sqlite3", create=True)
        db.append("install", plan(), when=at("18:00:00", FRI))
        for t, v in [("09:31:00", 100000), ("09:31:10", 200000)]:
            db.tick(batch(at(t), v), when=at(t))
        self.assertEqual(db.verify()["fills"], 3)

    def test_reconcile_missed_close_next_morning(self):
        db = self.db
        tue = at("09:31:10", TUE)
        db.tick(batch(tue), when=tue)
        self.assertIn(C, db.state()["holds"])
        before = db.overview()
        state, fills = db.append("reconcile", confirmed(), when=tue)
        self.assertEqual(fills, [])
        self.assertFalse(state["holds"])
        self.assertEqual(before["nav"], db.overview()["nav"])
        self.assertEqual(before["fills"], db.overview()["fills"])
        self.assertEqual(state["confirmed"]["day"], MON)
        new = at("09:32:00", TUE)
        s, _ = db.tick(batch(new, 300000), when=new)
        self.assertTrue(s["books"]["price"]["ready"])
        self.assertEqual(s["books"]["price"]["positions"][C]["locked"], 0)
        tm = at("15:03:04", TUE)
        s, _ = db.tick(batch(tm, 600000), when=tm)
        self.assertEqual(s["confirmed"]["day"], TUE)
        self.assertEqual(db.verify()["fills"], 3)

    def test_refuse_gap_missing_raw_or_wrong_before(self):
        for c, dt in [
            (confirmed(), at("14:59:59")),
            (confirmed(TUE), at("16:01:00", TUE)),
            (confirmed(prev=1020), at("16:00:00")),
            (confirmed(last=1500), at("16:00:00")),
            ({**confirmed(), "sha256": ""}, at("16:00:00")),
        ]:
            self.assertRaises(ValueError, self.db.append, "reconcile", c, when=dt)
        self.assertEqual(self.db.verify()["events"], 3)

    def test_close_after_late_reopen_is_final(self):
        late = at("19:00:01")
        s, _ = self.db.append("reconcile", confirmed(last=1010), when=late)
        self.assertEqual(s["books"]["price"]["positions"][C]["mark"], 1010)
        self.assertEqual(s["daily_close"], MON)
        s, _ = self.db.tick({}, when=at("19:00:03"))
        self.assertTrue(s["books"]["price"]["ready"])
        self.assertEqual(self.db.verify()["points"], 6)
        self.assertRaises(
            ValueError, self.db.append, "reconcile", confirmed(), when=at("19:10:00")
        )
