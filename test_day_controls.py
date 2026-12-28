"""Offline sensitivity checks using only private temporary ledgers."""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import day_controls as ctrl
from forward.drill import fake_batch
from ledger import tradable_qty
from test_system_review import CLOSE, OPEN, fixture, session


class ControlTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.j = fixture(tmp.name)
        self.s = self.j.state()
        spec = ctrl.definition(self.s)
        self.lock = {
            "created": "2026-12-27T20:30:00+08:00",
            "spec": spec,
            "digest": ctrl.digest(spec),
        }

    def check(self):
        head = self.j.head()
        with self.j.snapshot() as j:
            j.verify()
            result = ctrl.compare(j, j.state(), self.lock)
        self.assertEqual(head, self.j.head())
        return result

    def test_empty_legs_and_lots(self):
        self.assertEqual(ctrl.prorate([], 0), [])
        for c, n in [("sh.688999", 601), ("sz.000002", 1100)]:
            for b in range(0, 1500000, 12493):
                orders = [
                    {
                        "side": "buy",
                        "requested": n,
                        "code": c,
                        "reference": 1234,
                        "filled": 0,
                    }
                ]
                out = ctrl.prorate(orders, b)
                self.assertLessEqual(ctrl.value(out), b)
                for item in out:
                    self.assertEqual(
                        item["requested"], tradable_qty(c, item["requested"])
                    )
                    self.assertLessEqual(item["requested"], n)

    def test_budgets_do_not_create_orders(self):
        old = deepcopy(self.s)
        d = self.check()
        self.assertFalse(d["closed"])
        b = d["books"]["combined"]
        self.assertEqual(b["finance"]["sector"], 19_976_000)
        self.assertEqual(b["finance"]["planned"] - b["uniform"]["planned"], 44200)
        for name, rows in d["books"].items():
            self.assertLessEqual(rows["finance"]["sector"], 20_000_000)
            self.assertLessEqual(rows["uniform"]["planned"], rows["finance"]["planned"])
            self.assertLessEqual(rows["pressure"]["planned"], 40_000_000)
            self.assertTrue(all(row["pnl"] is None for row in rows.values()))
            if name != "combined":
                self.assertEqual(rows["original"], rows["finance"])
                self.assertEqual(rows["uniform"], rows["finance"])
        alts = ctrl.scenarios(self.s)
        self.assertEqual(self.s, old)
        for alt in alts.values():
            for k, book in alt["books"].items():
                src = {o["code"]: o for o in old["books"][k]["orders"]}
                for o in book["orders"]:
                    own = src[o["code"]]
                    self.assertLessEqual(o["requested"], own["requested"])
                    self.assertEqual(o, {**own, "requested": o["requested"]})
        self.assertEqual(self.j.state(), old)

    def test_replays_partial_and_missing_open(self):
        session(self.j)
        report = self.check()
        self.assertTrue(report["closed"])
        self.assertEqual(self.check(), report)
        for k, rows in report["books"].items():
            b = self.j.state()["books"][k]
            self.assertEqual(rows["original"]["pnl"], b["equity"] - self.s["start"])
            self.assertGreater(rows["pressure"]["parts"], 0)
            for row in rows.values():
                self.assertEqual(row["pnl"], row["market"] - row["paid"] - row["fees"])
                self.assertLessEqual(row["fin_market"], row["market"])

    def test_pause_no_imputed_trade(self):
        self.j.append("pause", when=OPEN)
        for n in (1, 11):
            t = OPEN + timedelta(seconds=n)
            self.j.tick(fake_batch(self.s, t, volume=n * 100000), when=t)
        self.j.tick(fake_batch(self.s, CLOSE, volume=9_000_000), when=CLOSE)
        d = self.check()
        self.assertTrue(d["closed"])
        for group in d["books"].values():
            self.assertTrue(
                all(row["parts"] == 0 and row["pnl"] == 0 for row in group.values())
            )

    def test_no_retroactive_registration(self):
        with (
            patch.object(ctrl, "SEAL", self.tmp / "test.json"),
            patch.object(ctrl, "Journal", return_value=self.j),
            patch.object(ctrl, "now", return_value=OPEN),
        ):
            with self.assertRaises(ValueError):
                ctrl.freeze()
            self.assertFalse(ctrl.SEAL.exists())
        self.lock["created"] = ctrl.iso(OPEN)
        with self.assertRaises(ValueError):
            self.check()

    def test_rejects_config_or_quantity_change(self):
        self.lock["spec"]["quantities"]["finance"]["price"].clear()
        self.lock["digest"] = ctrl.digest(self.lock["spec"])
        with self.assertRaises(ValueError):
            self.check()

    def test_skip_result_on_incomplete_close(self):
        for n in (2, 12):
            t = OPEN + timedelta(seconds=n)
            self.j.tick(fake_batch(self.s, t, volume=n * 100000), when=t)
        quotes = fake_batch(self.s, CLOSE, volume=9_000_000)
        drop = next(iter(self.j.state()["books"]["combined"]["positions"]))
        quotes.pop(drop)
        self.j.tick(quotes, when=CLOSE)
        d = self.check()
        self.assertFalse(d["closed"])
        self.assertTrue(all(row["pnl"] is None for row in d["books"]["price"].values()))
