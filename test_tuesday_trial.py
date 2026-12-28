"""All inputs are private dictionaries. Nothing can reach the paper journal or the network."""

from copy import deepcopy
from dataclasses import asdict, replace
from datetime import timedelta
from unittest import TestCase

import tuesday_trial as trial
from forward import BENCH
from forward.drill import fake_batch
from forward.execution import new_book
from ledger import charges
from test_system_review import POLICY


class TrialTests(TestCase):
    def setUp(self):
        self.codes = [f"sh.60{i:04}" for i in range(43)]
        self.refs = {BENCH: 389996, **dict.fromkeys(self.codes, 1000)}
        self.groups = {"price": self.codes[:3], "combined": self.codes[3:11]}
        self.spec = {
            "key": "fixture",
            "policy": POLICY,
            "prices": self.refs,
            "groups": self.groups,
            "low": 388680,
            "high": 390631,
            "positions": {
                "price": dict.fromkeys(self.groups["price"], 300),
                "combined": dict.fromkeys(self.groups["combined"], 300),
                "defensive": dict.fromkeys(self.codes[11:], 300),
            },
            "limits": {k: dict.fromkeys(cs, 100) for k, cs in self.groups.items()},
        }
        self.state = {
            "day": trial.NEXT,
            "key": "fixture",
            "start": 100000000,
            "policy": POLICY,
            "books": {},
            "confirmed": {"day": trial.SESSION},
            "paused": False,
            "holds": {},
            "bad": {},
            "benchmark_ok": True,
            "refs": self.refs,
        }
        for k, group in self.spec["positions"].items():
            b = new_book(self.state["start"])
            b["positions"] = {
                c: {"qty": 300, "cost": 300000, "mark": 1000, "locked": 0}
                for c in group
            }
            b["orders"] = [{"code": c, "capacity": 10000000} for c in group]
            b["cash"] -= len(group) * 300000
            self.state["books"][k] = b

    def tick(self, sec, down=43, index=388679, up=0, exceptions=None, changed=False):
        at = trial.DECISION + timedelta(seconds=sec)
        state = deepcopy(self.state)
        q = fake_batch(
            state, at, 1000000 + 10000 * sec, source="sina" if changed else "tencent"
        )
        for i, c in enumerate(self.codes):
            last = 990 if i < down else 1010 if len(self.codes) - 1 - i < up else 1000
            if exceptions and c in exceptions:
                last = 1010
            q[c] = replace(
                q[c], last=last, bid=last - 1, ask=last + 1, low=980, high=1020
            )
        q[BENCH] = replace(q[BENCH], last=index, high=395000, low=385000)
        raw = {c: asdict(v) for c, v in q.items()}
        state["seen"] = deepcopy(raw)
        return at, "sample", state, raw

    def close(self):
        st = deepcopy(self.state)
        st["confirmed"] = {"day": trial.NEXT, "prices": dict.fromkeys(self.codes, 960)}
        return trial.DECISION + timedelta(hours=5, seconds=10), "sample", st, {}

    def result(self, *rows):
        before = deepcopy(rows)
        r = trial.replay(self.spec, rows)
        self.assertEqual(rows, before)
        self.assertFalse(r["trade"])
        return r

    def test_weak_sale_only_after_two_new_quotes_and_relative_pnl(self):
        a, b, c, d = [self.tick(t) for t in (-15, -5, 2, 12)]
        first = self.result(a, b, c)
        self.assertEqual(first["sales"], [])
        self.assertIsNone(first["delta_fen"])
        r = self.result(a, b, c, d, self.tick(22), self.close())
        self.assertEqual(r["decision"]["state"], "weak")
        self.assertEqual(len(r["sales"]), 11)
        self.assertEqual(sum(f["qty"] for f in r["sales"]), 1100)
        for f in r["sales"]:
            self.assertEqual(
                (f["qty"], f["side"], f["price"], f["at"][11:19]),
                (100, "sell", 989, "10:00:12"),
            )
        diff = 100 * (989 - 960) - charges(trial.NEXT, 98900, True, POLICY).total
        self.assertEqual(
            r["delta_fen"], {"price": 3 * diff, "combined": 8 * diff, "defensive": 0}
        )
        self.assertEqual(sum(sum(i.values()) for i in r["unfilled"].values()), 0)

    def test_strong_borderline_mixed_and_strict_breadth(self):
        for args, expected in [
            ({"index": 390632, "up": 29, "down": 0}, "strong"),
            ({"index": 390631, "up": 43, "down": 0}, "mixed"),
            ({"index": 388680}, "mixed"),
            ({"down": 28}, "mixed"),
            ({"down": 29}, "weak"),
        ]:
            r = self.result(self.tick(-15, **args), self.tick(-5, **args), self.close())
            self.assertEqual(r["decision"]["state"], expected)
            self.assertFalse(r["sales"])

    def test_same_weak_stocks_required_in_both_frames(self):
        a = self.tick(-15, exceptions=[self.codes[2], self.codes[5], self.codes[6]])
        b = self.tick(-5, exceptions=[self.codes[1], self.codes[7]])
        r = self.result(a, b)
        self.assertEqual(r["decision"]["state"], "weak")
        self.assertEqual(r["decision"]["cuts"], {})
        r = self.result(a, self.tick(-5))
        self.assertEqual(len(r["decision"]["cuts"]["combined"]), 6)
        self.assertEqual(len(r["decision"]["cuts"]["price"]), 2)
        self.assertNotIn(self.codes[2], r["decision"]["cuts"]["price"])

    def test_gaps_stale_switched_source_or_changing_reference_skip(self):
        a = self.tick(-15)
        skips = [
            [a],
            [a, a],
            [a, self.tick(-5, changed=True)],
            [self.tick(-48), self.tick(-5)],
            [self.tick(-40), self.tick(-29)],
            [a, self.tick(0)],
        ]
        for key, val in [
            ("holds", {"foo": "风险"}),
            ("paused", True),
            ("benchmark_ok", False),
            ("bad", {self.codes[-1]: "过期"}),
        ]:
            b = self.tick(-5)
            b[2][key] = val
            skips.append([a, b])
        for key, val in [
            ("prev", 998),
            ("code", self.codes[5]),
            ("stamp", "2026-12-29T09:58:43+08:00"),
        ]:
            b = self.tick(-5)
            for rec in [b[2]["seen"], b[3]]:
                rec[self.codes[-1]][key] = val
            skips.append([a, b])
        for action in ["locked", "missing", "cash"]:
            b = self.tick(-5)
            if action == "locked":
                b[2]["books"]["price"]["positions"][self.codes[0]]["locked"] = 300
            if action == "missing":
                del b[3][self.codes[1]]
            if action == "cash":
                b[2]["books"]["price"]["breached"] = True
            skips.append([a, b])
        for seq in skips:
            r = self.result(*seq, self.tick(5), self.tick(15), self.close())
            self.assertEqual(r["decision"]["state"], "unavailable")
            self.assertFalse(r["sales"])
            self.assertIsNone(r["delta_fen"])

    def test_no_fills_from_warmup_stale_or_low_liquidity(self):
        a, b, c, d = [self.tick(t) for t in (-15, -5, 2, 12)]
        r = self.result(a, b, c, self.tick(300), self.close())
        self.assertFalse(r["sales"])
        for key, val in [
            ("bid_size", 0),
            ("bid", 900),
            ("volume", c[3][self.codes[0]]["volume"]),
        ]:
            probe = deepcopy(d)
            for group in [probe[2]["seen"], probe[3]]:
                group[self.codes[0]][key] = val
            r = self.result(a, b, c, probe, self.close())
            self.assertEqual(len(r["sales"]), 10)
            self.assertEqual(r["unfilled"]["price"][self.codes[0]], 100)
        r = self.result(a, b, c, self.tick(12, changed=True), self.close())
        self.assertFalse(r["sales"])

    def test_late_drop_does_not_rewrite_signal(self):
        r = self.result(
            self.tick(-15, index=389000),
            self.tick(-5),
            self.tick(0),
            self.tick(10),
            self.close(),
        )
        self.assertEqual(r["decision"]["state"], "mixed")
        self.assertFalse(r["sales"])
        self.assertEqual(sum(r["delta_fen"].values()), 0)

    def test_missing_followup_is_not_a_zero_return(self):
        a, b, c, d = [self.tick(t) for t in (-15, -5, 2, 12)]
        for seq in ([a, b], [a, b, c], [a, b, c, self.tick(12, changed=True)]):
            r = self.result(*seq, self.close())
            self.assertEqual(r["decision"]["state"], "weak")
            self.assertEqual(r["sales"], [])
            self.assertEqual(
                r["delta_fen"], {"price": None, "combined": None, "defensive": 0}
            )
        k = self.codes[0]
        for group in [d[2]["seen"], d[3]]:
            group[k]["stamp"] = c[3][k]["stamp"]
            group[k]["volume"] = c[3][k]["volume"]
            group[k]["amount"] = c[3][k]["amount"]
        r = self.result(a, b, c, d, self.close())
        self.assertEqual(r["unverified"], {"price": [k]})
        self.assertIsNone(r["delta_fen"]["price"])
        self.assertGreater(r["delta_fen"]["combined"], 0)

    def test_insufficient_depth_gives_zero_and_no_fictitious_sale(self):
        a, b, c, d = [self.tick(t) for t in (-15, -5, 2, 12)]
        for group in [d[2]["seen"], d[3]]:
            for code in self.codes:
                group[code]["bid_size"] = 0
        r = self.result(a, b, c, d, self.close())
        self.assertEqual(r["unverified"], {})
        self.assertFalse(r["sales"])
        self.assertEqual(r["delta_fen"], {"price": 0, "combined": 0, "defensive": 0})

    def test_last_two_rounds_only_and_no_lookahead(self):
        a, b, c, d = [self.tick(t) for t in (-15, -5, 2, 12)]
        old = self.tick(-35, down=0, up=43, index=391000)
        r = self.result(old, a, b, c, d, self.close())
        self.assertEqual(r["decision"]["state"], "weak")
        self.assertEqual(len(r["sales"]), 11)
        b[2]["bad"][self.codes[39]] = "失联"
        r = self.result(old, a, b, c, d, self.close())
        self.assertEqual(r["decision"]["state"], "unavailable")
        self.assertIsNone(r["delta_fen"])
        self.assertFalse(r["sales"])

    def test_partial_depth_cannot_exceed_qty_and_expenses_apply_per_lot(self):
        k = self.codes[0]
        self.spec["positions"]["price"][k] = 900
        self.spec["limits"]["price"][k] = 300
        b = self.state["books"]["price"]
        b["positions"][k].update(qty=900, cost=900000)
        b["cash"] -= 600000
        seq = [self.tick(t) for t in (-15, -5, 2, 12, 22, 32, 42)]
        for _, _, s, raw in seq:
            for rec in [s["seen"], raw]:
                rec[k]["bid_size"] = 100
        r = self.result(*seq, self.close())
        sales = [x for x in r["sales"] if x["code"] == k]
        self.assertEqual([x["qty"] for x in sales], [100, 100, 100])
        self.assertEqual(
            sum(x["cost"] for x in sales),
            3 * charges(trial.NEXT, 98900, True, POLICY).total,
        )
        self.assertEqual(r["unfilled"]["price"][k], 0)

    def test_strict_upper_and_lower_boundaries_and_missing_indices(self):
        for a, b in [
            (self.tick(-15), self.tick(-5, index=388680)),
            (
                self.tick(-15, index=390631, up=43, down=0),
                self.tick(-5, index=390632, up=43, down=0),
            ),
        ]:
            self.assertEqual(
                self.result(a, b, self.close())["decision"]["state"], "mixed"
            )
        bad = self.tick(-5)
        bad[3].pop(BENCH)
        self.assertEqual(
            self.result(self.tick(-15), bad, self.close())["decision"]["state"],
            "unavailable",
        )
