"""Offline synthetic timestamps, split fills, and a disposable local paper journal."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from alpha import ROOT, safeguard
from alpha.common import read, sha
from forward.clock_cn import parse
from forward.drill import fake_batch
from forward.journal import Journal
from p0 import desk, fill_clock, reconcile, supermind
from test_p0_desk import TRADE
from test_p0_reconcile import (
    CANCEL,
    DAY,
    FILL,
    GROUPS,
    SECOND,
    csv_data,
    sample_data,
    synthetic,
)


def timed(*pairs):
    return io.StringIO(
        "\n".join(
            [reconcile.TIMED_HEADER, *[row + "," + DAY + " " + at for row, at in pairs]]
        )
        + "\n"
    )


def sm(*pairs):
    return io.StringIO(
        "\n".join(
            [
                supermind.HEADER,
                *[
                    TRADE.replace("09:40:00", at)
                    .replace("MX17", "T" + str(i))
                    .replace(",300,", "," + str(n) + ",")
                    for i, (at, n) in enumerate(pairs)
                ],
            ]
        )
        + "\n"
    )


class FillClock(unittest.TestCase):
    def setUp(self):
        scope = patch.object(safeguard, "COUNTS", GROUPS)
        scope.start()
        self.addCleanup(scope.stop)
        self.data = sample_data()

    def check_file(self, source, stream, cutoff=None):
        report = desk.project(
            self.data, source=source, arm="price", stream=stream, cutoff=cutoff
        )
        return report["books"]["price"]

    def test_both_boundaries(self):
        t = self.check_file(
            "app",
            timed(
                (FILL, "09:30:00"),
                (SECOND, "09:59:59.999999+08:00"),
                (CANCEL, "10:15:00"),
            ),
        )
        self.assertEqual(t["times"], {"early": 0, "window": 300, "late": 0})
        self.assertEqual(t["problem_count"], 0)
        self.assertEqual(t["rows"][0]["cancelled"], 1)
        self.assertEqual(self.check_file("app", csv_data(FILL, SECOND))["times"], None)

    def test_match_by_day_conceals_different_window(self):
        for source, stream in [
            ("app", timed((FILL, "09:40:00"), (SECOND, "10:00:00"))),
            ("supermind", sm(("10:00:00", 200), ("09:59:59.999", 100))),
        ]:
            book = self.check_file(source, stream)
            row = book["rows"][0]
            self.assertEqual(
                (row["local_qty"], row["qty"], row["window_qty"], row["late_qty"]),
                (300, 300, 100, 200),
            )
            self.assertEqual(book["problem_count"], 1)
            self.assertIn("同窗股数不同", row["problems"])
            self.assertIn("10:00 起有成交", row["problems"])
        self.assertEqual(row["average"], "10.019969")
        self.assertEqual(row["cost"], "3.7")
        self.assertEqual(
            self.check_file("supermind", sm(("09:29:59", 5), ("09:30:00", 295)))[
                "times"
            ]["early"],
            5,
        )

    def test_strict_clock_and_missing(self):
        for stamp in (
            "09:41",
            "09:41:00+00:00",
            "09:87:00",
            "09:40:00Z",
            "09:40:00.0000001",
            "",
        ):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                self.check_file("app", timed((FILL, stamp)))
        for typ, stream in [
            ("app", timed((FILL, "09:31:11.1"))),
            ("supermind", sm(("09:31:11.1", 300))),
        ]:
            with self.assertRaises(ValueError):
                self.check_file(typ, stream, parse(DAY + "T09:31:11+08:00"))
        with self.assertRaises(ValueError):
            self.check_file("app", timed((FILL, "09:41:01"), (FILL, "10:00:00")))
        with self.assertRaises(ValueError):
            self.check_file(
                "app", io.StringIO(reconcile.TIMED_HEADER + "\n" + FILL + "\n")
            )
        with self.assertRaises(ValueError):
            self.check_file(
                "app",
                io.StringIO(
                    timed((FILL, "09:45:05"))
                    .getvalue()
                    .replace(DAY + " ", "2026-12-29 ")
                ),
            )
        with self.assertRaises(ValueError):
            fill_clock.Split(0, 3, 2).audit(6, 3)

    def test_report_and_local_fence(self):
        data = self.data
        report = reconcile.report(
            data,
            "price",
            reconcile.compare(
                data, "price", timed((FILL, "09:29:00"), (SECOND, "09:31:00"))
            ),
        )
        self.assertIn("|100|200|0|", report)
        self.assertIn("同窗股数不同", report)
        plan, state, fills = synthetic()
        fills[1]["stamp"] = DAY + "T10:00:00+08:00"
        with self.assertRaises(ValueError):
            reconcile._orders(state, plan, fills)

    def test_totals_are_not_trades_or_unknown_amounts(self):
        def sheet(*lines):
            return io.StringIO("\n".join([reconcile.TOTAL_HEADER, *lines]) + "\n")

        value = f"{DAY},price,true,sz.099999,buy,300"
        book = self.check_file("app", sheet(value))
        self.assertTrue(book["only_qty"])
        self.assertIsNone(book["times"])
        row = book["rows"][0]
        self.assertEqual(row["qty"], 300)
        self.assertEqual(row["problems"], [])
        self.assertTrue(
            all(
                row[x] is None
                for x in ["cost", "fills", "average", "cancelled", "gross"]
            )
        )
        self.assertIn(
            "数量吻合",
            reconcile.report(
                self.data, "price", reconcile.compare(self.data, "price", sheet(value))
            ),
        )
        other = value.replace("sz.099999", "sh.600001")
        missing = self.check_file("app", sheet(other))["rows"]
        item = next(r for r in missing if r["code"] == "sz.099999")
        self.assertEqual(item["problems"], ["CSV缺记录"])
        self.assertIsNone(item["qty"])
        zero = self.check_file("app", sheet(value[:-3] + "0"))["rows"][0]
        self.assertEqual(zero["qty"], 0)
        self.assertIn("股数不同", zero["problems"])
        for mix in [
            [],
            [value, value],
            [value, FILL],
            [value.replace("true", "false")],
            [value.replace("price", "combined")],
            [value.replace("300", "3.5")],
            [value.replace("300", "1e5")],
            [value.replace("099999", "09999-")],
        ]:
            with self.subTest(mix=mix), self.assertRaises(ValueError):
                self.check_file("app", sheet(*mix))

    def test_separate_slippage_from_reported_fees(self):
        plan, state, fills = synthetic()
        for record in fills:
            record["at"] = record["stamp"]
            record["fees"] = {"commission": record["cost"] - 10, "impact": 10}
        self.data["books"] = reconcile._orders(state, plan, fills)
        rows = csv_data(FILL.replace("1.05", "0.95"), SECOND[:-1] + "1.90")
        result = self.check_file("app", rows)
        self.assertEqual(result["problem_count"], 0)
        r = result["rows"][0]
        self.assertEqual(
            (r["local_explicit"], r["local_impact"], r["local_cost"], r["cost"]),
            ("2.85", "0.20", "3.05", "2.85"),
        )
        self.assertEqual(r["local_gross"], r["gross"])
        fills[1]["fees"]["impact"] = 11
        with self.assertRaises(ValueError):
            reconcile._orders(state, plan, fills)

    def test_bad_match_stamp_rejected_independently_of_quote(self):
        plan, state, fills = synthetic()
        for time in ("10:00:00", "09:42:59", "09:45:01"):
            fills[1]["at"] = DAY + "T" + time + "+08:00"
            with self.subTest(time=time), self.assertRaises(ValueError):
                reconcile._orders(state, plan, fills)
        state["asof"] = DAY + "T10:00:01+08:00"
        fills[1].update(at=DAY + "T10:00:00+08:00", stamp=DAY + "T09:59:59+08:00")
        with self.assertRaises(ValueError):
            reconcile._orders(state, plan, fills)

    def test_matched_partial_not_a_discrepancy(self):
        plan, state, fills = synthetic()
        state["books"]["price"]["orders"][0]["requested"] = 500
        self.data["books"] = reconcile._orders(state, plan, fills)
        for origin, stream in [
            ("app", csv_data(FILL, SECOND)),
            ("supermind", sm(("09:31:00", 300))),
        ]:
            b = self.check_file(origin, stream)
            self.assertEqual(b["problem_count"], 0)
            self.assertEqual(b["local_incomplete"], 1)
        self.assertIn(
            "两边相同，均未完成计划",
            reconcile.report(
                self.data,
                "price",
                reconcile.compare(self.data, "price", csv_data(FILL, SECOND)),
            ),
        )

    def test_generated_templates_preserve_user_files(self):
        with TemporaryDirectory(prefix="test-blank-") as temp:
            root = Path(temp)
            with (
                patch.object(desk, "REPORTS", root),
                patch.object(desk, "PAGE", root / "test.html"),
                patch.object(reconcile, "snapshot", return_value=self.data),
            ):
                desk.build()
                for name, blank in desk.templates():
                    self.assertEqual((root / name).read_bytes(), blank)
                    (root / name).write_bytes(blank + b"not a real trade\n")
                desk.build()
                for name, blank in desk.templates():
                    self.assertEqual(
                        (root / name).read_bytes(), blank + b"not a real trade\n"
                    )
                self.assertNotIn("not a real trade", desk.PAGE.read_text())

    def test_displayed_average_tie_does_not_hide_price_difference(self):
        data = self.data
        o = data["books"]["price"][0]
        o.local.qty = 30000
        o.local.gross_fen = 30000000
        rows = csv_data(FILL, SECOND.replace("200,10.02", "29900,10.00"))
        row = self.check_file("app", rows)["rows"][0]
        self.assertEqual(row["average"], row["local_avg"])
        self.assertNotEqual(row["gross"], row["local_gross"])
        self.assertIn("均价不同", row["problems"])


class SimulatedRoundTrip(unittest.TestCase):
    def test_full_first_session_on_a_disposable_copy(self):
        signal = ROOT / "artifacts/forward/signals" / (safeguard.SIGNAL + ".json")
        if not signal.is_file():
            self.skipTest("缺少封存计划")
        original = sha(signal)
        plan = read(signal)["plan"]
        with TemporaryDirectory(prefix="p0-match-") as temp:
            journal = Journal(Path(temp) / "trial.sqlite3", create=True)
            journal.append(
                "install", plan, when=parse(safeguard.SIGNAL + "T18:00:00+08:00")
            )
            for stamp, volume, amount in [
                ("09:30:01", 100000, 500000),
                ("09:30:11", 400000, 200),
                ("09:30:21", 5000000, 500000),
                ("10:00:00", 7000000, 500000),
            ]:
                now = parse(DAY + "T" + stamp + "+08:00")
                quotes = fake_batch(journal.state(), now, volume=volume, size=amount)
                _, burst = journal.tick(quotes, when=now)
                if stamp in ("09:30:01", "10:00:00"):
                    self.assertFalse(burst)
            fills = list(journal.records("fills"))
            self.assertGreater(len(fills), 59)
            self.assertEqual(journal.verify()["fills"], len(fills))
            state = journal.state()
            local = reconcile._orders(state, plan, fills)
            for omit in ("at", "fees"):
                bad = [dict(fills[0]), *fills[1:]]
                bad[0].pop(omit)
                with self.assertRaises(ValueError):
                    reconcile._orders(state, plan, bad)
            self.assertTrue(
                any(x.local.impact_fen > 0 for rows in local.values() for x in rows)
            )
            synthetic_data = {
                "before": False,
                "books": local,
                "session": DAY,
                "asof": state["asof"],
                "events": 5,
                "head": "z" * 64,
            }
            for arm, orders in local.items():
                app = [reconcile.TIMED_HEADER]
                sm_rows = [supermind.HEADER]
                for i, f in enumerate(fills):
                    if f["arm"] != arm:
                        continue
                    code = f["code"]
                    px = reconcile._money(f["price"])
                    cost = reconcile._money(f["cost"] - f["fees"]["impact"])
                    app.append(
                        f"{DAY},{arm},R{i},{code},{f['side']},filled,{f['qty']},{px},{cost},{f['at']}"
                    )
                    sm_rows.append(
                        f"{DAY},{arm},true,{code[3:]}.{code[:2].upper()},{f['at']},Z{i},{f['qty']},SIDE.{f['side'].upper()},12.3456,1,0,1"
                    )
                for tag, rows in [("app", app), ("supermind", sm_rows)]:
                    model = desk.project(
                        synthetic_data,
                        arm=arm,
                        source=tag,
                        stream=io.StringIO("\n".join(rows) + "\n"),
                        cutoff=now,
                    )
                    result = model["books"][arm]
                    self.assertEqual(
                        result["times"]["window"], sum(x.local.qty for x in orders)
                    )
                    self.assertEqual(result["times"]["late"], 0)
                    self.assertTrue(
                        all(
                            r["local_qty"] == r["qty"]
                            and r["local_fills"] == r["fills"]
                            for r in result["rows"]
                        )
                    )
                    self.assertFalse(
                        any(
                            "不同" in reason
                            for r in result["rows"]
                            for reason in r["problems"]
                        )
                    )
                    self.assertNotIn(
                        "R0,", desk.page(dict(model, captured=state["asof"])).decode()
                    )
            self.assertEqual(journal.verify()["fills"], len(fills))
            self.assertEqual(sha(signal), original)
