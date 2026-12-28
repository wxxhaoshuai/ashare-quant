"""Report controls, synthetic test accounts and missing-data tests. No simulated live ticks."""

import csv
import io
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import review_system as review
from alpha.common import read
from forward import ARCHIVE
from forward.clock_cn import parse
from forward.drill import fake_batch
from forward.journal import Journal
from ledger import charges

OPEN = parse(review.SESSION + "T09:30:00+08:00")
CLOSE = OPEN + timedelta(hours=5, minutes=30)
END = OPEN + timedelta(minutes=30)
PLAN = read(ARCHIVE / "signals" / (review.SIGNAL + ".json"))["plan"]
POLICY = PLAN["policy"]


def fixture(directory):
    j = Journal(Path(directory) / "experiment.sqlite3", create=True)
    j.append("install", PLAN, when=parse("2026-12-26T16:38:49+08:00"))
    return j


def capture(j, at):
    before = j.head()
    with (
        patch.object(review, "Journal", return_value=j),
        patch.object(review, "now", return_value=at),
    ):
        result = review.collect()
    if before != j.head():
        raise AssertionError("a report must not advance the test journal")
    return result


def session(j):
    state = j.state()
    for i in (1, 11, 21, 31):
        t = OPEN + timedelta(seconds=i)
        j.tick(fake_batch(state, t, 100000 * i, size=1200), when=t)
    j.tick({}, when=END)
    j.tick(fake_batch(state, CLOSE, 8_000_000), when=CLOSE)


class OpeningCoverage(TestCase):
    def data(self, rows, at=END):
        return review.coverage(
            [(OPEN + timedelta(seconds=s), idx, ok) for s, idx, ok in rows],
            OPEN,
            END,
            at,
            10,
        )

    def test_exactly_five_minutes_then_sleep(self):
        result = self.data([(s, True, True) for s in range(0, 300, 10)])
        self.assertEqual((result["sampled"], result["elapsed"]), (30, 180))
        self.assertEqual(result["gap"], 1510)
        self.assertEqual(result["tail"], 1510)
        self.assertEqual(result["cells"], [3] * 30 + [0] * 150)

    def test_in_progress_ignores_current_bucket_and_duplicates(self):
        d = self.data(
            [
                (0, False, True),
                (1, True, False),
                (10, False, False),
                (11, False, True),
                (21, True, True),
                (34, True, True),
            ],
            OPEN + timedelta(seconds=39),
        )
        self.assertEqual(d["rounds"], 6)
        self.assertEqual(d["cells"][:5], [2, 1, 3, None, None])
        self.assertEqual((d["sampled"], d["index"], d["ready"]), (3, 2, 1))

    def test_preopen_empty_end_and_out_of_window(self):
        d = self.data([], OPEN - timedelta(minutes=1))
        self.assertEqual(d["elapsed"], 0)
        self.assertIsNone(d["gap"])
        d = self.data([(-1, 1, 1), (1800, 1, 1)], CLOSE)
        self.assertEqual((d["rounds"], d["gap"]), (0, 1800))
        self.assertEqual(self.data([(700, 0, 0), (1299, 1, 1)])["gap"], 700)
        with self.assertRaises(ValueError):
            self.data([(2, 1, 1), (1, 1, 1)])

    def test_valuation_gaps_include_failed_polls_and_endpoints(self):
        result = self.data(
            [(2, 1, 1), (12, 0, 1), (22, 1, 0), (32, 0, 0), (42, 1, 1), (52, 1, 1)],
            OPEN + timedelta(seconds=60),
        )
        self.assertEqual((result["gap"], result["complete_gap"]), (10, 40))
        self.assertEqual(result["complete_rounds"], 3)
        self.assertEqual(result["sampled"], 6)
        self.assertEqual(result["ready"], 3)
        self.assertEqual(result["gap_start"][11:19], "09:30:02")
        self.assertEqual(result["gap_end"][11:19], "09:30:42")
        empty = self.data([(s, 0, 0) for s in range(5, 1800, 10)])
        self.assertEqual(empty["gap"], 10)
        self.assertEqual(empty["complete_gap"], 1800)
        self.assertEqual(empty["ready"], 0)
        self.assertIsNone(self.data([], OPEN)["complete_gap"])

    def test_lunch_and_close_auction_do_not_count_as_outages(self):
        rows = [(OPEN + timedelta(seconds=i), 1, 1) for i in range(0, 19630, 10)]
        a, b = review.trading_hours(rows, CLOSE, 10)
        self.assertEqual([a["total"], b["total"]], [720, 702])
        self.assertEqual((a["complete_gap"], b["complete_gap"]), (10, 10))
        self.assertEqual((a["ready"], b["ready"]), (720, 702))
        early, late = review.trading_hours(rows[:720], OPEN + timedelta(hours=3), 10)
        self.assertEqual(early["ready"], 720)
        self.assertEqual(late["elapsed"], 0)
        self.assertIsNone(late["complete_gap"])

    def test_full_window_no_index_and_no_future(self):
        d = self.data([(i, 0, 1) for i in range(1, 1800, 10)])
        self.assertEqual(
            (d["sampled"], d["index"], d["ready"], d["gap"]), (180, 0, 0, 10)
        )
        with self.assertRaises(ValueError):
            self.data([(5, 1, 1)], OPEN)


class PaperDiagnostics(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.j = fixture(self.root)

    def test_preopen_concentration_overlap_and_publish(self):
        d = capture(self.j, OPEN - timedelta(seconds=1))
        self.assertFalse(d["ready"] or d["started"] or d["done"] or d["closed"])
        self.assertIsNone(d["settlement"])
        self.assertEqual(d["plan_overlap"]["unique"], 43)
        self.assertEqual(d["plan_overlap"]["repeated"], 15)
        self.assertEqual(d["plan_overlap"]["all"], ["兴业银行"])
        b = d["books"]["combined"]
        self.assertEqual(b["plan"]["sectors"]["J"]["value"], 38_291_600)
        self.assertEqual(b["plan"]["invested"], 95_670_500)
        self.assertEqual(b["costs"]["missing"], 20)
        self.assertIsNone(b["completion"])
        self.assertIsNone(b["live"])
        b["name"] = "</script><script>bad()</script>"
        review.publish(d, self.root)
        html = (self.root / "reports/system_review.html").read_text()
        self.assertNotIn(b["name"], html)
        self.assertEqual(read(self.root / "reports/system_review.json"), d)

    def test_quote_confirmation_only_distinct_times(self):
        refs = self.j.state()["refs"]
        c = "sh.601166"
        q = fake_batch(self.j.state(), OPEN)[c]

        def sample(n, **fields):
            stamp = review.iso(OPEN + timedelta(seconds=n))
            full = replace(q, stamp=stamp, **fields)
            return stamp, {"quotes": {c: asdict(full)}}

        def get(*rows):
            return review.open_prices(rows, refs, POLICY)

        self.assertEqual(get(sample(1), sample(1)), {})
        self.assertEqual(get(sample(1), sample(2, prev=1)), {})
        self.assertEqual(get(sample(1), sample(2)), {c: q.open})
        self.assertEqual(
            get(sample(1), sample(2), sample(3, open=q.open + 1, high=q.high + 1)), {}
        )
        self.assertEqual(get(sample(1), sample(2, open=0)), {})

    def test_daily_evidence_can_arrive_after_the_final_sample(self):
        from forward.reconcile import needed

        for i in (1, 11, 21, 31):
            t = OPEN + timedelta(seconds=i)
            self.j.tick(fake_batch(self.j.state(), t, 100000 * i, size=1200), when=t)
        self.j.tick({}, when=CLOSE)
        s = self.j.state()
        later = CLOSE + timedelta(hours=2)
        item = {
            "day": review.SESSION,
            "source": "BaoStock/close_data",
            "sha256": "a" * 64,
            "prices": {
                c: {"prev": s["refs"][c], "last": s["refs"][c]} for c in needed(s)
            },
        }
        self.j.append("reconcile", item, when=later)
        d = capture(self.j, later + timedelta(seconds=1))
        self.assertEqual(d["asof"], CLOSE.isoformat())
        self.assertTrue(d["closed"] and d["ready"])
        self.assertEqual(d["settlement"]["received"], later.isoformat())
        self.assertEqual(d["settlement"]["source"], item["source"])

    def test_open_missed_close_and_complete_bridge(self):
        session(self.j)
        d = capture(self.j, CLOSE + timedelta(minutes=1))
        self.assertTrue(d["ready"] and d["closed"] and d["done"])
        self.assertEqual(d["settlement"]["received"], CLOSE.isoformat())
        self.assertEqual(d["settlement"]["source"], "quotes")
        self.assertEqual(d["window"]["sampled"], 4)
        self.assertEqual(d["window"]["gap"], 1769)
        self.assertGreater(d["audit"]["fills"], 0)
        self.assertEqual(d["audit"]["max_error_fen"], 0)
        for b in d["books"].values():
            a = b["costs"]
            self.assertIsNotNone(a["bridge"])
            self.assertEqual(a["bridge"]["sim"], b["live"]["pnl"])
            self.assertEqual(a["bridge"]["unfilled"], 0)
            self.assertEqual(a["overnight"], 0)
            self.assertEqual(a["vs_last"], a["vs_open"])
            self.assertEqual(sum(b["pieces"].values()), a["fees"])
            self.assertEqual(b["live"]["locked"], b["live"]["invested"])
            self.assertGreater(b["partial"], 0)
            pos = b["positions"]
            self.assertEqual(pos["sellable"], 0)
            self.assertEqual(pos["shares"], pos["locked"])
            self.assertEqual(pos["first_possible"], "2026-12-29")
            att = pos["contributions"]
            self.assertEqual(att["leader_sum"] + att["other"], b["live"]["pnl"])
            self.assertEqual(att["positive"], 0)
            self.assertEqual(att["leaders"], [])

    def test_stale_and_missing_mark_hide_exposure(self):
        st = self.j.state()
        for i in (1, 11):
            t = OPEN + timedelta(seconds=i)
            self.j.tick(fake_batch(st, t, 250000 * i), when=t)
        d = capture(self.j, t)
        self.assertTrue(d["ready"])
        self.assertTrue(d["audit"]["fills"])
        self.assertFalse(capture(self.j, t + timedelta(seconds=27))["ready"])
        self.assertFalse(capture(self.j, CLOSE)["ready"])
        t += timedelta(seconds=10)
        self.j.tick({}, when=t)
        d = capture(self.j, t)
        self.assertIsNone(d["live_overlap"])
        for b in d["books"].values():
            self.assertIsNone(b["live"])
            self.assertIsNone(b["costs"]["bridge"])
            self.assertIsNone(b["positions"]["contributions"])
            self.assertGreater(b["positions"]["locked"], 0)

    def test_top_three_net_portfolio_and_invalid_lock(self):
        p = {n: {"qty": 1, "locked": 1, "cost": 1000} for n in "abcdef"}
        b = {"positions": p, "orders": [{"filled": 6}]}
        items = [
            {"code": c, "name": c, "value": 1000 + v}
            for c, v in zip(p, [40, 100, -90, 10, 0, 30])
        ]
        live = {"sectors": {"C": {"items": items}}, "pnl": 90}
        x = review.day_positions(b, live)["contributions"]
        self.assertEqual((x["positive"], x["negative"]), (4, 1))
        self.assertEqual([v["name"] for v in x["leaders"]], ["b", "a", "f"])
        self.assertEqual((x["leader_sum"], x["other"]), (170, -80))
        with self.assertRaises(ValueError):
            review.day_positions(b, {**live, "pnl": 91})
        p["a"]["locked"] = 0
        with self.assertRaises(ValueError):
            review.day_positions(b, None)

    def test_entry_times_reconcile_and_csv(self):
        session(self.j)
        d = capture(self.j, CLOSE + timedelta(seconds=5))
        csvrows = list(
            csv.DictReader(io.StringIO(review.entry_csv(d).decode("utf-8-sig")))
        )
        selected = list(self.j.records("fills"))
        self.assertEqual(sum(int(r["笔数"]) for r in csvrows), len(selected))
        for key, book in d["books"].items():
            account = [f for f in selected if f["arm"] == key]
            self.assertEqual(
                sum(x["qty"] for x in book["entries"]), book["positions"]["shares"]
            )
            for x in book["entries"]:
                fills = [t for t in account if t["code"] == x["code"]]
                self.assertEqual(x["first"], fills[0]["at"])
                self.assertEqual(x["last"], fills[-1]["at"])
                self.assertEqual(x["gross"], sum(f["gross"] for f in fills))
                self.assertEqual(x["fees"], sum(f["cost"] for f in fills))
                self.assertEqual(x["qty"], sum(f["qty"] for f in fills))
                r = next(
                    r
                    for r in csvrows
                    if r["账户"] == book["name"] and r["代码"] == x["code"]
                )
                self.assertEqual(r["首次买入时间"], fills[0]["at"][11:19])
                self.assertEqual(r["最后买入时间"], fills[-1]["at"][11:19])
                self.assertEqual(r["是否买足"], "是" if x["full"] else "否")
            account[0]["qty"] += 1
            with self.assertRaises(ValueError):
                review.entry_times(
                    self.j.state()["books"][key], account, PLAN["stocks"]
                )

    def test_first_day_guard(self):
        with patch.object(review, "KEY", "wrong"), self.assertRaises(ValueError):
            capture(self.j, OPEN)

    def test_partial_fills_and_opportunity_loss(self):
        qty, ref, px, entry = 200, 1010, 1020, 1025
        fee = charges(review.SESSION, qty * entry, False, POLICY).total
        f = {
            "code": "example",
            "side": "buy",
            "gross": qty * entry,
            "last": 1023,
            "qty": qty,
            "price": entry,
            "cost": fee,
        }
        o = {
            "code": "example",
            "side": "buy",
            "value": qty * entry,
            "fees": fee,
            "filled": qty,
            "requested": 400,
            "reference": ref,
        }

        def run(op, close, capital=1_000_000):
            return review.attribution([o], [f], op, close, POLICY, capital)

        a = run({"example": px}, {"example": 1050})
        self.assertEqual(a["bridge"]["unfilled"], 6_000)
        self.assertEqual(a["vs_open"], 1000)
        self.assertEqual(a["overnight"], 2000)
        self.assertEqual(a["vs_last"], 400)
        self.assertEqual(a["vs_ref"], 3000)
        self.assertEqual(
            run({"example": px}, {"example": 990})["bridge"]["unfilled"], -6000
        )
        self.assertIsNone(run({}, {"example": 1000})["vs_open"])
        self.assertIsNone(run({"example": px}, {})["bridge"])
        self.assertTrue(run({"example": px}, {"example": 1000}, 400_000)["unfunded"])
        changed = deepcopy(o)
        changed["value"] += 1
        with self.assertRaises(ValueError):
            review.attribution([changed], [f], {}, {}, POLICY, 1_000_000)
