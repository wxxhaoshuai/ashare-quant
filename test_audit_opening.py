"""Independent checks on synthetic book capacity, cents, timestamps and quantity."""

from copy import deepcopy
from tempfile import TemporaryDirectory
from unittest import TestCase

from audit_opening import capacity, inspect, validate_fill
from forward.journal import unpack
from test_system_review import POLICY, fixture, session


class AuditFill(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.j = fixture(tmp.name)
        session(self.j)
        self.fills = list(self.j.records("fills"))

    def test_independent_orders_and_cash(self):
        with self.j.snapshot() as j, j.reader() as db:
            s = j.state()
            out = inspect(db, s, j.plan(), self.fills)
            self.assertEqual(out["count"], len(self.fills))
            self.assertEqual(out["pair_time"], [10, 10])
            self.assertEqual(out["quote_age"], [0, 0])
            self.assertIsNone(inspect(db, s, j.plan(), []))
            self.assertGreater(out["capacity"]["over"], 0)
            with self.assertRaises(ValueError):
                inspect(db, s, j.plan(), self.fills[1:])
            bad = deepcopy(s)
            bad["books"]["price"]["cash"] += 1
            with self.assertRaises(ValueError):
                inspect(db, bad, j.plan(), self.fills)

    def test_each_field_must_reconcile(self):
        f = self.fills[0]
        with self.j.reader() as db:
            samples = [
                unpack(row[0])["quotes"][f["code"]]
                for row in db.execute(
                    "select payload from events where kind='sample' order by seq limit 2"
                )
            ]
        self.assertEqual(validate_fill(f, *samples, POLICY), (0, 10))
        for key in ("price", "cost", "gross", "volume_cap", "ask_size"):
            with self.assertRaises(ValueError):
                validate_fill({**f, key: f[key] + 1}, *samples, POLICY)
        for key, value in (
            ("source", "sina"),
            ("stamp", f["stamp"]),
            ("volume", samples[1]["volume"]),
        ):
            with self.assertRaises(ValueError):
                validate_fill(f, {**samples[0], key: value}, samples[1], POLICY)

    def test_combined_capacity_is_separate(self):
        a = {
            **self.fills[0],
            "arm": "price",
            "qty": 400,
            "ask_size": 750,
            "volume_cap": 850,
        }
        b = {**a, "arm": "defensive"}
        names = self.j.plan()["stocks"]
        self.assertEqual(capacity([a, b], names)["book"], 1)
        self.assertEqual(capacity([a, b], names)["flow"], 0)
        self.assertEqual(capacity([a, {**b, "qty": 300}], names)["over"], 0)
        with self.assertRaises(ValueError):
            capacity([a, a], names)
        with self.assertRaises(ValueError):
            capacity([a, {**b, "ask_size": 900}], names)
