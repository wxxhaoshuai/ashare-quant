"""Strict two-source reference evidence using disposable sample arrivals."""

from copy import deepcopy
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from alpha.common import digest, write
from check_session_quotes import SOURCES, compare_prices, receipts
from forward import BENCH
from forward.clock_cn import iso
from forward.drill import fake_batch
from test_system_review import CLOSE, OPEN, PLAN, POLICY, fixture


class PairedEvidence(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.j = fixture(scratch.name)
        self.s = self.j.state()
        self.c = "sh.601166"
        self.expected = {self.c: self.s["refs"][self.c]}
        self.at = OPEN + timedelta(seconds=100)
        self.rows = {
            src: {self.c: fake_batch(self.s, self.at, source=src)[self.c]}
            for src in SOURCES
        }
        self.source = SOURCES[1]

    def compare(self, rows, at=None, settled=False):
        return compare_prices(
            rows, [self.c], self.expected, self.expected, at or self.at, POLICY, settled
        )

    def test_refuses_incomplete_or_noncontemporaneous_comparisons(self):
        self.assertEqual(self.compare(self.rows)["verified"], 1)
        r = deepcopy(self.rows)
        r[self.source] = {}
        self.assertEqual(self.compare(r)["issues"][self.c], "missing")
        q = self.rows[self.source][self.c]
        for key, edit in [
            ("invalid", {"source": SOURCES[0]}),
            ("invalid", {"stamp": iso(self.at - timedelta(seconds=26))}),
            ("sources", {"open": q.open + 1, "high": q.open + 1}),
            ("range", {"open": 0}),
            ("prior", {"prev": q.prev - 1, "upper": q.upper - 1, "lower": q.lower - 1}),
        ]:
            if key == "prior":
                from ledger import price_limits

                lower, upper = price_limits(
                    self.c, iso(self.at)[:10], q.prev - 1, False
                )
                edit.update(upper=upper, lower=lower)
            r = deepcopy(self.rows)
            r[self.source][self.c] = replace(q, **edit)
            self.assertEqual(self.compare(r)["issues"][self.c], key)
        bad = {
            src: {self.c: replace(v[self.c], open=q.open + 2, high=q.high + 2)}
            for src, v in self.rows.items()
        }
        self.assertEqual(self.compare(bad)["issues"][self.c], "ledger")

    def test_require_true_close(self):
        self.assertEqual(self.compare(self.rows, CLOSE, True)["verified"], 0)
        closed = {
            src: {self.c: fake_batch(self.s, CLOSE, source=src)[self.c]}
            for src in SOURCES
        }
        self.assertEqual(
            self.compare(closed, CLOSE + timedelta(minutes=12), True)["verified"], 1
        )

    def packet(self):
        raw = {src: {self.c: asdict(data[self.c])} for src, data in self.rows.items()}
        return {
            "trade": False,
            "at": iso(self.at),
            "field": "open",
            "sequence": 1,
            "head": self.j.head()[1],
            "start": iso(self.at - timedelta(seconds=1)),
            "received": raw,
            "source_hash": digest(raw),
            "result": {"verified": 1},
        }

    def get(self, at=None):
        with self.j.snapshot() as j, j.reader() as db:
            return receipts(db, at or self.at, self.s, PLAN, self.expected, self.folder)

    def test_tamper_wrong_ledger_and_future_data(self):
        p = self.folder / "open093140.json"
        body = self.packet()
        write(p, body)
        out = self.get()
        self.assertEqual((out[0]["verified"], out[0]["planned"]), (1, 43))
        self.assertEqual(self.get(self.at - timedelta(seconds=4)), [])
        for key, val in (
            ("trade", True),
            ("head", "x"),
            ("source_hash", "bad"),
            ("field", "close"),
        ):
            write(p, {**body, key: val})
            with self.assertRaises(ValueError):
                self.get()

    def test_benchmark_cent_tolerance_is_only_for_previous_close(self):
        rec = {
            src: {BENCH: fake_batch(self.s, self.at, source=src)[BENCH]}
            for src in SOURCES
        }
        prev = self.s["refs"][BENCH]
        self.assertEqual(
            compare_prices(rec, [BENCH], {}, {BENCH: prev + 1}, self.at, POLICY, False)[
                "summary"
            ],
            {"ok": 1},
        )
        self.assertEqual(
            compare_prices(rec, [BENCH], {}, {BENCH: prev + 2}, self.at, POLICY, False)[
                "summary"
            ],
            {"prior": 1},
        )
