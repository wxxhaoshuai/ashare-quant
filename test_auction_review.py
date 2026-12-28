"""A same-price auction snapshot can confirm prev. It must never permit execution."""

from dataclasses import replace
from datetime import timedelta
from unittest import TestCase
from unittest.mock import patch

import auction_review as auction
from forward import quotes
from forward.clock_cn import iso
from test_forward_quotes import _row


class ReferenceOnly(TestCase):
    code = "sz.000001"

    def setUp(self):
        data, _ = quotes.parse(_row(self.code), [self.code], "tencent")
        self.dt = auction.BEGIN + timedelta(minutes=4)
        q = data[self.code]
        self.locked = replace(q, stamp=iso(self.dt), bid=q.last, ask=q.last)

    def test_same_price_accepted_for_reference_only(self):
        q = self.locked
        self.assertEqual(auction.classify(q, q.prev, self.dt), "indicative")
        self.assertEqual(auction.classify(q, q.prev + 1, self.dt), "different")
        with self.assertRaises(ValueError):
            quotes._checked(q)
        self.assertEqual(
            auction.classify(replace(q, bid=q.ask + 1), q.prev, self.dt), "rejected"
        )
        self.assertEqual(
            auction.classify(replace(q, lower=1), q.prev, self.dt), "rejected"
        )
        self.assertEqual(
            auction.classify(q, q.prev, self.dt - timedelta(seconds=1)), "outside"
        )
        for t in [auction.MATCH, auction.OPEN]:
            self.assertNotIn(
                auction.classify(replace(q, stamp=iso(t)), q.prev, t),
                ("regular", "indicative"),
            )
        self.assertEqual(auction.classify(q, q.prev, auction.OPEN), "outside")

    def test_both_providers_do_not_mutate_quotes(self):
        c = self.code
        bid = f"{self.locked.bid / 100:.2f}"
        for src, changes in [
            (
                "sina",
                {6: bid, 7: bid, 11: bid, 21: bid, 30: auction.SESSION, 31: "09:19:00"},
            ),
            ("tencent", {9: bid, 19: bid, 30: "20261228091900"}),
        ]:
            blob = _row(c, src, changes)

            def check(raw, source=src):
                return auction.analyze(raw, [c], source, {c: self.locked.prev}, self.dt)

            self.assertEqual(check(blob), {c: "indicative"})
            self.assertEqual(check(blob + blob), {c: "duplicate"})
            self.assertEqual(check(blob + b"fragment"), {c: "incomplete"})
            self.assertEqual(check(blob + b"no_row;"), {c: "bad_batch"})
            accepted, errors = quotes.parse(blob, [c], src)
            self.assertFalse(accepted)
            self.assertIn("交叉或锁定", errors[0])

    def test_shortcut_gates_and_never_fetches_after_a_health_failure(self):
        with (
            patch.object(auction, "now", return_value=self.dt),
            patch("alpha.preflight.main", return_value=7),
            patch.object(auction, "collect") as collect,
        ):
            self.assertEqual(auction.preflight(), 7)
            collect.assert_not_called()
        with (
            patch.object(auction, "now", return_value=auction.MATCH),
            patch("p0.preflight.main", return_value=0) as cli,
        ):
            self.assertEqual(auction.preflight(), 0)
            cli.assert_called_once_with(network=True)
        with (
            patch.object(auction, "now", return_value=self.dt),
            patch("alpha.preflight.main", return_value=0),
            patch.object(auction, "collect", return_value={}),
            patch.object(auction, "display", return_value=3),
        ):
            self.assertEqual(auction.preflight(), 3)
