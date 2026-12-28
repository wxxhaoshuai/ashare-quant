"""Boundary tests for locked evidence, publication and the separate prospective inbox."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quality import inbox
from quality.packets import mask, sections
from quality.reading import interpret
from quality.report import metrics, sheet
from quality.study import select
from surprise import digest

STAMP = "2027-01-08T17:01:30+08:00"
ASOF = STAMP[:10]


def example():
    return {
        "id": "1234567890",
        "code": "600123",
        "period": "2026-12-31",
        "date": "2027-01-07",
        "known_day": "2027-01-08",
        "name": "甲乙股份",
        "observed": "2027-01-08T16:15:30+08:00",
        "sealed": "2026-12-15T10:54:21+08:00",
        "sha": "a" * 64,
        "estimate": 876543211222,
        "low": 999999990022,
        "file": "data/surprise/pdf/1234567890.pdf",
        "quotes": [{"quote": "甲乙股份2026年订单增加。", "page": 1}],
    }


class Evidence(unittest.TestCase):
    def test_no_text(self):
        x = {"alias": "001", "quotes": []}
        y = interpret("001 UUU 0 缺失／缺页吗", x)
        self.assertEqual(y["cited"], [])
        for line in ("001 VHD 0 放量／订单", "001 UUU 1 缺失／缺页吗"):
            with self.assertRaises(ValueError):
                interpret(line, x)

    def test_strict(self):
        x = {**example(), "alias": "001"}
        for line in (
            "001 CHD 1 价格高／需要核对",
            "001 VH? 1 成交／核对",
            "001 VHD 1,1 订单／不足",
            "002 VHD 1 订单／不足",
            "001 VHD 2 订单／不足",
            "001 VHD 1 <img>／不足",
            "001 VHD 1 订单",
            "001 VHD 0 缺失／不足",
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                interpret(line, x)

    def test_page_boundaries_and_mask(self):
        text = "一、其他\n二、业绩变动原因说明\n订单增长。\n材料成本\f仍有压力。\n三、风险提示\n不能引用。"
        actual = sections(text)
        self.assertEqual([q["page"] for q in actual], [1, 1, 2])
        self.assertEqual(actual[1]["quote"] + actual[2]["quote"], "材料成本仍有压力。")
        out = mask("2026年甲乙股份订单，2025年2000-3500万元。", example())
        self.assertEqual(out, "T年本公司订单，T-1年2000-3500万元。")
        self.assertNotIn("二零二五年", inbox.hide("二零二五年", example()))

    def test_context_timing_rank_and_missing(self):
        x = {"strength": "H", "date": ASOF, "key": "case"}
        row = {
            "event_key": "case",
            "signal": "2026-12-25",
            "industry_date": "2026-09-30",
            "state": "偏强",
            "industry": "能源",
            "industry_rank": 10,
            "ranked": 20,
        }
        self.assertEqual(select(x, row)["arms"], "ABCD")
        self.assertEqual(select(x, None)["arms"], "AB")
        self.assertEqual(select(x, {**row, "industry_rank": 11})["arms"], "AB")
        self.assertEqual(select({**x, "strength": "L"}, row)["arms"], "AD")
        self.assertEqual(select(x, {**row, "state": "偏弱"})["arms"], "AB")
        for changes in (
            {"signal": ASOF},
            {"industry_date": row["signal"]},
            {"signal": "2026-12-24"},
            {"industry_rank": 21},
            {"event_key": "another"},
        ):
            with self.assertRaises(ValueError):
                select(x, {**row, **changes})

    def test_no_false_zero_or_formula(self):
        row = metrics(
            {
                "active": False,
                "within": True,
                "total": 0,
                "drawdown": 0,
                "cagr": 0,
                "hit": False,
                "hits": 0,
            }
        )
        for k in ("total", "within", "drawdown", "cagr", "hit", "hits"):
            self.assertIsNone(row[k])
        self.assertIn("'=bad", sheet(["证券"], [["=bad"]]))


class Prospective(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.temp = self.base / "inbox"
        self.answer = self.base / "result.txt"
        self.signature = digest(b"fresh")
        self.rows = [example()]
        clock = patch.object(inbox, "now", return_value=STAMP)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def start(self, reply=None):
        return inbox.process(self.temp, self.rows, ASOF, self.signature, reply)

    def test_no_event_no_packet(self):
        self.rows = []
        self.assertEqual(self.start(), {"pending": 0, "accepted": 0})
        self.assertFalse(self.temp.exists())

    def test_export_import_no_guessing(self):
        out = self.start()
        path = out["file"]
        public = path.read_text()
        for k in (
            "code",
            "period",
            "name",
            "file",
            "estimate",
            "low",
            "id",
            "known_day",
        ):
            self.assertNotIn(str(self.rows[0][k]), public)
        self.assertIn(path.stem, public)
        self.assertEqual(self.start(), out)
        self.answer.write_text(
            path.stem + "\n001 VHD 1 订单增加／如何持续", encoding="utf-8-sig"
        )
        result = self.start(self.answer)
        data = inbox.checked_file(result["receipt"])
        self.assertEqual(
            data["items"][0]["cited"][0]["quote"], self.rows[0]["quotes"][0]["quote"]
        )
        self.assertFalse(data["trading_allowed"])
        self.assertEqual(data["received"], STAMP)
        self.assertEqual(self.start()["pending"], 0)
        with self.assertRaises(ValueError):
            self.start(self.answer)
        bad = json.loads(result["receipt"].read_text())
        bad["content"]["received"] = "2026-12-12T16:30:00+08:00"
        result["receipt"].write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            self.start()

    def test_expired_edited_or_wrong_packet(self):
        p = self.start()["file"]
        for reply in (
            "wrong\n001 VHD 1 放量／待复核",
            p.stem + "\n001 VHD 2 放量／待复核",
        ):
            self.answer.write_text(reply)
            with self.assertRaises(ValueError):
                self.start(self.answer)
        self.answer.write_text(p.stem + "\n001 VHD 1 放量／待复核")
        self.clock.return_value = "2027-01-09T08:00:00+08:00"
        with self.assertRaises(ValueError):
            self.start(self.answer)
        self.clock.return_value = STAMP
        p.write_text("changed")
        with self.assertRaises(ValueError):
            self.start(self.answer)
        self.assertFalse(list(self.temp.glob("*.receipt.json")))

    def test_no_same_day_seal_or_early_use(self):
        for change in (
            {"date": "2026-12-15"},
            {"known_day": "2027-01-09"},
            {"observed": "2027-01-08T22:00:00+08:00"},
        ):
            self.rows = [{**example(), **change}]
            with self.assertRaises(ValueError):
                self.start()

    def test_late_changes_require_new_input(self):
        p = self.start()["file"]
        self.answer.write_text(p.stem + "\n001 VHD 1 放量／待复核")
        self.signature = digest(b"new edition")
        with self.assertRaises(ValueError):
            self.start(self.answer)
        self.assertNotEqual(p, self.start()["file"])


if __name__ == "__main__":
    unittest.main()
