"""Synthetic paper records only. No live ledger or application needed."""

import io
import sqlite3
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from alpha import safeguard
from forward.clock_cn import parse
from forward.journal import SCHEMA, Journal, packed
from forward.util import digest, encode
from p0 import reconcile as review

DAY = "2026-12-28"
CODE = "sz.099999"
GROUPS = {"price": 1, "combined": 1, "defensive": 1}
FILL = f"{DAY},price,X1,{CODE},buy,filled,100,10.01,1.05"
SECOND = f"{DAY},price,X2,{CODE},buy,filled,200,10.02,2"
CANCEL = f"{DAY},price,X3,{CODE},buy,cancelled,0,0.00,0"


def csv_data(*rows):
    return io.StringIO("\n".join([review.HEADER, *rows]) + "\n")


def synthetic():
    policy = {"paper_only": True}
    stamp = DAY + "T09:45:00+08:00"
    plan = {
        "session": DAY,
        "signal": "2026-12-25",
        "policy": policy,
        "stocks": {CODE: {"name": "演示甲", "close": 1000}},
    }
    books = {}
    for i, arm in enumerate(GROUPS):
        order = {
            "id": f"{DAY}/{arm}/{CODE}",
            "code": CODE,
            "side": "buy",
            "reference": 1000,
            "requested": 300 + i * 100,
            "filled": 0,
            "fees": 0,
            "value": 0,
        }
        books[arm] = {"breached": False, "ready": True, "orders": [order], "fills": 0}
    state = {
        "key": digest(plan),
        "signal": plan["signal"],
        "session": DAY,
        "first_session": DAY,
        "paused": False,
        "holds": {},
        "policy": policy,
        "asof": stamp,
        "books": books,
    }
    books["price"]["orders"][0].update(filled=300, value=300500, fees=305)
    books["price"]["fills"] = 2
    fills = [
        {
            "arm": "price",
            "id": f"{DAY}/price/{CODE}",
            "code": CODE,
            "side": "buy",
            "qty": n,
            "price": p,
            "gross": n * p,
            "cost": cost,
            "stamp": DAY + time + "+08:00",
        }
        for n, p, cost, time in [
            (100, 1001, 105, "T09:40:00"),
            (200, 1002, 200, "T09:43:00"),
        ]
    ]
    return plan, state, fills


def sample_data():
    plan, state, fills = synthetic()
    with patch.object(safeguard, "COUNTS", GROUPS):
        return {
            "before": False,
            "books": review._orders(state, plan, fills),
            "session": DAY,
            "asof": state["asof"],
            "events": 3,
            "head": "a" * 64,
        }


class Review(unittest.TestCase):
    def test_csv_increments_and_cancellation(self):
        data = sample_data()
        rows = review.compare(data, "price", csv_data(FILL, SECOND, CANCEL))
        self.assertEqual(rows[0]["issues"], [])
        self.assertEqual(rows[0]["external"], review.Totals(300, 300500, 305, 2, 1))
        self.assertEqual(rows[0]["external"].average_yuan, "10.0167")
        report = review.report(data, "price", rows)
        self.assertIn("|3005.00|3005.00|3.05|3.05|", report)
        self.assertNotIn("X1", report)
        self.assertNotIn("combined", report)
        self.assertEqual(review.Totals().average_yuan, "—")

    def test_discrepancies_and_outer_join(self):
        def diff(*lines):
            return review.compare(sample_data(), "price", csv_data(*lines))

        self.assertIn("CSV部分成交", diff(FILL, CANCEL)[0]["issues"])
        self.assertIn(
            "CSV超计划", diff(FILL, SECOND, FILL.replace("X1", "X4"))[0]["issues"]
        )
        self.assertIn("CSV无成交", diff(CANCEL)[0]["issues"])
        different = FILL.replace("10.01,1.05", "10.00,1.06")
        self.assertEqual(diff(different, SECOND)[0]["issues"], ["均价不同", "费用不同"])
        rows = diff(FILL.replace("buy", "sell"), SECOND.replace(CODE, "sh.699999"))
        self.assertEqual(len(rows), 3)
        self.assertIn("CSV缺记录", rows[1]["issues"])
        for i in [0, 2]:
            self.assertIn("计划外成交", rows[i]["issues"])
            self.assertEqual(rows[i]["requested"], 0)

    def test_reject_untrusted_csv(self):
        for bad in [
            FILL,
            SECOND.replace("X2", "X1"),
            SECOND.replace(DAY, "2026-12-29"),
            SECOND.replace("price", "combined"),
            SECOND.replace("filled", "pending"),
            SECOND.replace("filled", "cancelled"),
            CANCEL.replace("0.00", "1.00"),
            SECOND.replace(CODE, "099999"),
            SECOND.replace("buy", "BUY"),
            SECOND.replace("200", "2.5"),
            SECOND.replace("200", "0"),
            SECOND.replace("10.02", "0"),
            SECOND.replace("10.02", "1002e-2"),
            SECOND.replace("10.02", "10.021"),
            SECOND.replace("10.02", "NaN"),
            SECOND.replace("10.02", "+9"),
            SECOND[:-1] + "-1",
            SECOND + ",junk",
            SECOND.replace("X2", "=2+1"),
            SECOND.replace("X2", "\t@demo"),
            SECOND.replace(CODE, "-demo"),
            SECOND.replace("X2", ""),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                review.read_csv(csv_data(FILL, bad), "price")
        for raw in [
            io.StringIO(""),
            csv_data(),
            io.StringIO(review.HEADER + ",extra\n" + FILL),
        ]:
            with self.assertRaises(ValueError):
                review.read_csv(raw, "price")

    def test_refuse_inconsistent_local_records(self):
        with patch.object(safeguard, "COUNTS", GROUPS):
            plan, state, fills = synthetic()
            for bad in [
                fills[:1],
                fills * 2,
                [dict(fills[0], cost=5), fills[1]],
                [dict(fills[0], stamp="2026-12-29"), fills[1]],
            ]:
                with self.assertRaises(ValueError):
                    review._orders(state, plan, bad)
            plan["stocks"][CODE]["name"] = "=demo"
            with self.assertRaises(ValueError):
                review._orders(state, plan, fills)

    def test_one_sqlite_snapshot_no_write(self):
        plan, state, fills = synthetic()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.db"
            with closing(sqlite3.connect(path)) as db, db:
                db.executescript(SCHEMA)
                db.execute(
                    "INSERT INTO events VALUES(1,?, 'install', ?, '', ?, ?)",
                    (state["asof"], packed(plan), digest(state), safeguard.INITIAL),
                )
                db.execute("INSERT INTO current VALUES(1,1,?)", (packed(state),))
                for i, f in enumerate(fills):
                    db.execute(
                        "INSERT INTO fills VALUES(1,?,?,?,?,?)",
                        (i, "price", CODE, f["stamp"], encode(f).decode()),
                    )
            journal = Journal(path)
            before = path.read_bytes()
            with (
                patch.object(review, "Journal", return_value=journal),
                patch.object(safeguard, "verify_inputs") as verify,
                patch.object(safeguard, "COUNTS", GROUPS),
                patch.object(safeguard, "KEY", digest(plan)),
                patch.object(review, "now", return_value=parse(state["asof"])),
                patch.object(journal, "connection", wraps=journal.connection) as conn,
            ):
                data = review.snapshot()
                conn.assert_called_once_with()
                verify.assert_called_once_with()
                self.assertEqual(data["books"]["price"][0].local.qty, 300)
                self.assertEqual(data["books"]["combined"][0].local.qty, 0)
                with (
                    patch.object(safeguard, "KEY", "replaced"),
                    self.assertRaises(ValueError),
                ):
                    review.snapshot()
            self.assertEqual(before, path.read_bytes())

    def test_cli_defaults_and_exclusive_export(self):
        def cli(*args):
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = review.main(args)
            return code, stdout.getvalue()

        with (
            TemporaryDirectory() as folder,
            patch.object(review, "snapshot", return_value=sample_data()) as snap,
        ):
            self.assertEqual(cli("template"), (0, review.HEADER + "\n"))
            snap.assert_not_called()
            text = cli("plan")[1]
            self.assertEqual(text.count(review.NOTICE), 3)
            self.assertEqual(text.count("|10.00|未设|"), 3)
            self.assertIn("演示甲", text)
            dest = Path(folder) / "lists"
            self.assertEqual(cli("plan", "--out-dir", str(dest))[0], 0)
            self.assertEqual(len(list(dest.iterdir())), 3)
            first = dest / f"{DAY}-price.md"
            self.assertEqual(first.read_text(), cli("plan", "--arm", "price")[1])
            self.assertNotIn("combined", first.read_text())
            self.assertEqual(cli("plan", "--out-dir", str(dest))[0], 2)
            path = Path(folder) / "demo.csv"
            for lines, expected in [
                ([FILL, SECOND], 0),
                ([CANCEL], 1),
                ([FILL, FILL], 2),
            ]:
                raw = csv_data(*lines).getvalue().encode("utf-8-sig")
                path.write_bytes(raw)
                self.assertEqual(
                    cli("compare", "--arm", "price", "--csv", str(path))[0], expected
                )
                self.assertEqual(path.read_bytes(), raw)
