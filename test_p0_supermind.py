"""In-memory synthetic Trade records only."""

import csv
import io
import unittest
from datetime import datetime
from decimal import Decimal, localcontext
from enum import Enum
from types import SimpleNamespace

from p0 import supermind as sm

DAY = "2026-12-28"
STAMP = DAY + "T09:40:00"
HEADER = (
    "session,arm,simulation_only,order_book_id,trading_datetime,exec_id,"
    "last_quantity,side,last_price,commission,tax,transaction_cost"
)
FILL = f"{DAY},price,true,099999.SZ,{STAMP},X1,100,SIDE.BUY,10.01234567,0.1,0.2,0.3"


class Side(Enum):
    BUY = 1
    SELL = 2


def trade(**changes):
    fields = {
        "order_book_id": "099999.SZ",
        "trading_datetime": datetime.fromisoformat(STAMP),
        "exec_id": "X1",
        "last_quantity": 100,
        "side": Side.BUY,
        "last_price": Decimal("10.01234567"),
        "commission": 0.1,
        "tax": 0.2,
        "transaction_cost": 0.3,
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


def read(*rows, arm="price"):
    return sm.read_csv(io.StringIO("\n".join([HEADER, *rows]) + "\n", newline=""), arm)


class SuperMind(unittest.TestCase):
    def test_roundtrip_split_fills_and_side(self):
        self.assertEqual(sm.HEADER, HEADER)
        trades = [
            trade(),
            trade(
                exec_id=2,
                last_quantity=200,
                last_price=Decimal("10.01234570"),
                transaction_cost=0.1 + 0.2,
                trading_datetime=datetime.fromisoformat(STAMP + ".123450+08:00"),
            ),
            trade(exec_id="X3", side=Side.SELL, last_quantity=7),
            trade(exec_id="X4", order_book_id="699999.SH", side="SIDE.BUY"),
            trade(exec_id="X5", order_book_id="399999.SZ", last_price=1e-7),
        ]
        raw = sm.export_trades(iter(trades), "price", simulation_only=True)
        self.assertEqual(raw.splitlines()[:2], [HEADER, FILL])
        self.assertIn("10.01234570,0.1,0.2,0.30000000000000004", raw)
        self.assertIn(STAMP + ".123450+08:00", raw)
        self.assertIn(",0.0000001,", raw)
        with localcontext() as context:
            context.prec = 3
            groups = sm.read_csv(io.StringIO(raw), "price")
            self.assertEqual(len(groups), 4)
            buy = groups["sz.099999", "buy"]
            self.assertEqual((buy.qty, buy.fills), (300, 2))
            self.assertEqual(buy.average_yuan, "10.01234569")
            self.assertEqual(buy.reported_cost_yuan, "0.60000000000000004")
            sell = groups["sz.099999", "sell"]
            self.assertEqual((sell.qty, sell.average_yuan), (7, "10.01234567"))
            self.assertEqual(groups["sh.699999", "buy"].qty, 100)
            self.assertEqual(groups["sz.399999", "buy"].average_yuan, "0.0000001")

    def test_precision_and_scope(self):
        price = "100.000000000000000000000001"
        for arm in ("combined", "defensive"):
            raw = sm.export_trades(
                [
                    trade(
                        last_price=Decimal(price),
                        trading_datetime=STAMP.replace("T", " "),
                    )
                ],
                arm,
                simulation_only=True,
            )
            result = sm.read_csv(io.StringIO(raw), arm)["sz.099999", "buy"]
            self.assertEqual(result.average_yuan, price)
            with self.assertRaises(ValueError):
                sm.read_csv(io.StringIO(raw), "price")
        self.assertEqual(sm.Totals().average_yuan, "—")
        self.assertEqual(sm.Totals().reported_cost_yuan, "0")

    def test_reject_invalid_csv_and_duplicate_ids_across_groups(self):
        for raw in ("", HEADER, HEADER + ",extra\n" + FILL, FILL, HEADER + '\n"'):
            with self.assertRaises((ValueError, csv.Error)):
                sm.read_csv(io.StringIO(raw), "price")
        with self.assertRaises(ValueError):
            read(FILL, arm="unknown")
        with self.assertRaisesRegex(ValueError, "重复"):
            read(FILL, FILL.replace("099999.SZ", "699999.SH").replace("BUY", "SELL"))
        for bad in ("", FILL + ",extra", FILL.rsplit(",", 1)[0]):
            with self.assertRaises(ValueError):
                read(FILL, bad)
        number_errors = ["-1", "+1", "1e1", "NaN", "inf", "1_0", " 1", "１", "", ".1"]
        errors = {
            "session": ["2026-12-29", ""],
            "arm": ["combined", "defensive", "unknown"],
            "simulation_only": ["false", "1", "", "True"],
            "order_book_id": [
                "099999.SH",
                "699999.SZ",
                "99999.SZ",
                "099999",
                "099999.sz",
            ],
            "trading_datetime": [
                DAY,
                "2026-12-29 09:40:00",
                STAMP + "+00:00",
                STAMP + "Z",
                DAY + "T09:65:00",
                DAY + "T24:00:00",
                STAMP + ".1234567",
            ],
            "exec_id": ["", "=X1", "@A", "-ABC", "X" * 65, "X\rX"],
            "last_quantity": number_errors + ["0", "1.0", "1" * 13],
            "side": ["buy", "SELL", "SIDE.CANCEL"],
            "last_price": number_errors + ["0.0", "0." + "1" * 25],
            "commission": number_errors + ["0.11"],
            "tax": number_errors + ["0.19"],
            "transaction_cost": number_errors + ["0.300000002", "0.29"],
        }
        for column, values in errors.items():
            for value in values:
                fields = FILL.split(",")
                fields[HEADER.split(",").index(column)] = value
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaises(ValueError),
                ):
                    read(",".join(fields))

    def test_export_requires_explicit_and_consistent_simulation(self):
        with self.assertRaises(TypeError):
            sm.export_trades([trade()], "price")
        for flag in (False, 1, None, "true"):
            with self.assertRaises(ValueError):
                sm.export_trades([trade()], "price", simulation_only=flag)
        for trades in [
            [],
            [trade(), trade()],
            [SimpleNamespace()],
            [trade(arm="defensive")],
            [trade(session="2026-12-29")],
            [trade(simulation_only=False)],
            [trade(exec_id=True)],
            [trade(last_price=float("inf"))],
            [trade(last_price=Decimal("1e1000000"))],
            [trade(last_price="1e-2")],
            [trade(last_quantity=False)],
            [trade(transaction_cost=0.31)],
            [trade(side=1)],
            [trade(transaction_cost="0.3\r" + FILL.replace("X1", "X2"))],
        ]:
            with self.subTest(trades=trades), self.assertRaises(ValueError):
                sm.export_trades(trades, "price", simulation_only=True)
