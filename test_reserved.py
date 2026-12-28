"""Guard the continuation and its append-only paper journal with small artificial accounts."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reserved
from features import CONFIG
from ingest import ROOT, sha
from ledger import Bar, Ledger, Order
from paper import immutable
from reconcile import verify


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(CONFIG.read_bytes())
        self.specs = json.loads((ROOT / "conversions.json").read_bytes())

    def test_change_and_release_without_cash_creation(self):
        expected = {"sh.600837": 620, "sh.601989": 133, "sh.601059": 521}
        for e in self.specs:
            with self.subTest(event=e["old"]):
                a = Ledger(self.cfg)
                old, new = e["old"], e["new"]
                start = {old: 1000, new: 100}
                a.holdings = start.copy()
                a.day = "2025-01-02"
                cash = a.cash
                a.begin(e["effective"])
                reserved.convert(a, e)
                qty = 100 + expected[old]
                self.assertEqual(a.holdings, {new: qty})
                self.assertEqual(a.sellable(new), 100)
                self.assertEqual(a.cash, cash)

                def sell(signal, a=a, new=new, qty=qty):
                    return a.trade(
                        Order(signal, a.day, new, -qty, 10**10), Bar(1000, 1000, True, False)
                    )

                self.assertEqual(sell("2025-01-02")["reason"], "unavailable_shares")
                a.close({new: 1000})
                a.begin(e["tradeable"])
                self.assertEqual(a.sellable(new), qty)
                self.assertEqual(sell(e["effective"])["filled"], -qty)
                a.close({})
                self.assertEqual(a.holdings, {})
                book = verify(
                    a.nav, a.orders, a.flows, a.positions, self.cfg, opening={"shares": start}
                )
                self.assertEqual(book["max_difference_fen"], 0)
                self.assertEqual(book["payments"], 2)

    def test_wrong_date_and_locked_shares(self):
        e = self.specs[0]
        a = Ledger(self.cfg)
        a.holdings = {e["old"]: 100}
        with self.assertRaisesRegex(ValueError, "conversion date"):
            reserved.convert(a, e)
        a.begin(e["effective"])
        a.locked[e["old"]].append((e["tradeable"], 100))
        with self.assertRaisesRegex(ValueError, "pending lots"):
            reserved.convert(a, e)

    def test_nonholder_does_not_receive_stock(self):
        a = Ledger(self.cfg)
        a.begin(self.specs[0]["effective"])
        reserved.convert(a, self.specs[0])
        self.assertEqual(a.flows, [])
        self.assertEqual(a.holdings, {})


class Seals(unittest.TestCase):
    def test_paper_is_idempotent_and_refuses_amendments(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "paper.json"
            first = immutable(path, {"date": "2021-06-11", "cash": 1234})
            self.assertEqual(immutable(path, {"cash": 1234, "date": "2021-06-11"}), first)
            with self.assertRaisesRegex(ValueError, "immutable"):
                immutable(path, {"date": "2021-06-11", "cash": 1235})
            self.assertEqual(sha(path), first)

    def test_repeat_submission_cannot_recompute(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = folder / "evaluation.json"
            result.write_text("{}")
            (folder / "reserved-completed.json").write_text(json.dumps({"sha256": sha(result)}))
            with (
                patch.object(reserved, "OUT", folder),
                patch.object(reserved, "check_lock", return_value={}),
                patch.object(reserved, "latest", return_value=result),
                patch.object(reserved, "selected_scores") as score,
            ):
                self.assertEqual(reserved.run(), result)
                result.write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError, "modified"):
                    reserved.run()
                score.assert_not_called()
