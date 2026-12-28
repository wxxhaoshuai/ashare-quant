"""A reproducible accelerated full day on the immutable first watch list.

Never opens the account database. The sealed signal supplies only names, ranks and
prior closes. All quotes, interruptions, and ledger rows here are temporary fixtures.
"""

import unittest
from collections import Counter
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from forward import ARCHIVE, BENCH, HOME
from forward.clock_cn import parse, phase
from forward.drill import fake_batch
from forward.execution import check_quote
from forward.feed import compare
from forward.journal import Journal
from forward.metrics import describe
from forward.quotes import Quote
from forward.util import digest, read
from forward.watch import Engine

DAY = "2026-12-25"
FIRST = ARCHIVE / "signals" / (DAY + ".json")
PROBE = HOME / "probes" / DAY / "latest.json"


@unittest.skipUnless(FIRST.exists(), "首周封存样本未随项目提供")
class FullSession(unittest.TestCase):
    def setUp(self):
        initial = read(FIRST)
        self.plan = initial["plan"]
        self.assertEqual(initial["key"], digest(self.plan))

    @unittest.skipUnless(PROBE.exists(), "首周公开报价未随项目提供")
    def test_archived_close_size_and_book_quality(self):
        key = read(PROBE)["file"]
        archive = read(PROBE.parent / (key + ".json"))
        self.assertEqual(digest(archive), key)
        groups = archive["groups"]
        report = archive["report"]
        self.assertEqual(compare(self.plan, groups, parse(report["measured"])), report)
        if not report["complete"]:
            self.skipTest("最近一次人工抓取未返回完整行情")
        self.assertEqual(report["aligned"], 301)
        te = groups["tencent"]["quotes"]
        si = groups["sina"]["quotes"]
        for code in te:
            for raw in (te[code], si[code]):
                q = Quote(**raw)
                self.assertFalse(
                    check_quote(
                        q,
                        parse(DAY + "T20:00:00+08:00"),
                        self.plan["policy"],
                        settle=True,
                    )
                )
            if code != BENCH:
                for side in ("ask_size", "bid_size"):
                    self.assertLessEqual(te[code][side], si[code][side])
                    self.assertLessEqual(si[code][side] - te[code][side], 100)

    def test_full_session(self):
        plan = self.plan
        with TemporaryDirectory(prefix="paper-session-") as root:
            db = Journal(Path(root) / "simulated.sqlite3", create=True)
            initial, _ = db.append("install", plan, when=parse(DAY + "T18:00:00+08:00"))
            t = parse(plan["session"] + "T09:29:40+08:00")
            end = parse(plan["session"] + "T15:01:00+08:00")
            counts = Counter()
            outages = {11, 12, 41, 250, 251}

            def quotes(symbols, cfg, clock, preferred):
                counts["calls"] += 1
                n = counts["calls"]
                counts[phase(t)] += 1
                if n in outages:
                    counts["failures"] += 1
                    return {}, ["合成断线"]
                return fake_batch(
                    initial,
                    t,
                    volume=800_000 * n,
                    source="sina" if 69 <= n < 80 else "tencent",
                ), []

            controller = Engine(db, clock=lambda: t, fetcher=quotes)
            controller.start()
            # Feed a deterministic ten-second grid. Network backoff has a separate unit test.
            while t <= end:
                if phase(t) == "break":
                    t = t.replace(hour=12, minute=59, second=50)
                controller.step()
                t += timedelta(seconds=10)
            self.assertEqual(
                counts, Counter(calls=1423, am=720, pm=702, after=1, failures=5)
            )
            s = db.state()
            self.assertEqual(s["daily_close"], plan["session"])
            self.assertEqual(len(s["closes"]), 1)
            note = describe(s)["opening"]
            self.assertEqual(note["rounds"], 180)
            self.assertAlmostEqual(note["ratio"], 177 / 180)
            self.assertEqual(note["sources"]["sina"], 11 * len(initial["symbols"]))
            self.assertEqual(note["first_fill"][11:19], "09:30:10")
            all_fills = list(db.records("fills"))
            self.assertTrue(all_fills)
            self.assertTrue(
                all(
                    f["stamp"][:10] == plan["session"]
                    and "09:30:00" <= f["stamp"][11:19] < "10:00:00"
                    for f in all_fills
                )
            )
            for arm, b in s["books"].items():
                cash = initial["start"] - sum(
                    f["gross"] + f["cost"] for f in all_fills if f["arm"] == arm
                )
                expected = cash + sum(
                    initial["refs"][c] * x["qty"] for c, x in b["positions"].items()
                )
                self.assertEqual(b["cash"], cash)
                self.assertEqual(b["equity"], expected)
                self.assertEqual(s["closes"][0]["books"][arm]["equity"], expected)
            result = db.verify()
            self.assertEqual(result["points"], len(initial["books"]) * counts["calls"])
            self.assertEqual(result["max_error_fen"], 0)
