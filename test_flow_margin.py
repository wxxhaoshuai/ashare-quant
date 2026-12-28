"""Offline controls for dated financing data and table alignment."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from flow import margin as m


class MarginMoney(unittest.TestCase):
    def test_reported_whole_yuan_and_precision(self):
        self.assertEqual(m.yuan("3,567,811,503"), 3_567_811_503)
        self.assertEqual(m.yuan("0"), 0)
        self.assertEqual(m.yuan(-20, signed=True), -20)
        for bad in (None, True, "1,05", "-1", 1.2, "", "5.01", "--", "N/A"):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                m.yuan(bad)
        self.assertEqual(m.displayed("4,580.93"), 458_093_000_000)
        for bad in ("4580.9", "4580", "4,580.938"):
            with self.assertRaises(ValueError):
                m.displayed(bad)

    def test_no_etf_cdr_or_unrecognized_securities(self):
        for exchange, raw in (("sh", "510050"), ("sh", "689009"), ("sz", "159001")):
            self.assertIsNone(m.security(exchange, raw))
        self.assertEqual(m.security("sh", "688123"), "sh.688123")
        self.assertEqual(m.security("sz", "000001"), "sz.000001")
        for exchange, bad in (
            ("sh", "000001"),
            ("sz", "600123"),
            ("sh", "68"),
            ("sz", "123"),
            ("sz", 23),
        ):
            with self.assertRaises(ValueError):
                m.security(exchange, bad)

    def test_distinguish_missing_day_not_listed_and_real_zero(self):
        d = "2026-12-11"
        frame = pd.DataFrame(
            {
                "date": [d, d],
                "code": ["sh.600123", "sz.000001"],
                "buy": [0, 20],
                "balance": [20, 30],
                "repay": pd.array([0, None], dtype="Int64"),
            }
        )
        cases = pd.DataFrame(
            {
                "date": [d, d, d, "2026-12-10"],
                "code": ["sh.600123", "sz.000001", "sz.000002", "sz.000001"],
            }
        )
        annotated = m.coverage(frame, cases)
        self.assertEqual(
            annotated.status.tolist(),
            ["披露买入为零", "已披露", "未列入当日明细", "缺少当日来源"],
        )
        self.assertEqual(annotated.loc[0, "buy"], 0)
        self.assertTrue(annotated.loc[2:, "buy"].isna().all())
        self.assertTrue(annotated.loc[1:, "repay"].isna().all())

    def test_current_day_alerts_do_not_impute_or_revise(self):
        previous = {"sh.600000": 10_000}
        current = [
            ("2026-12-11", "sh.600000", 1_500, 11_400, 0),
            ("2026-12-11", "sh.600123", 0, 12, 500),
        ]
        aggregate = {"balance_all": 11_400, "buy_all": 1_500, "repay_all": 0}
        first = m.reconciliation({}, None, current, aggregate)
        self.assertIsNone(first["residual"])
        results = m.reconciliation(previous, 10_000, current, aggregate)
        self.assertEqual(results["paired"], 1)
        self.assertEqual(results["max_abs_residual"], 100)
        self.assertFalse(results["balance_alert"])
        self.assertTrue(
            m.reconciliation({"sh.600000": 10_100}, 10_000, current, aggregate)[
                "balance_alert"
            ]
        )
        self.assertTrue(
            m.reconciliation(previous, 50_000, current, aggregate)["balance_alert"]
        )
        self.assertEqual(current[0][3:], (11_400, 0))

    def test_no_silent_pagination_loss(self):
        d = "2026-12-11"
        rows = [{"opDate": "20261211"}]
        payload = {
            "detailsDate": "20261211",
            "tabType": "mxtype",
            "actionErrors": [],
            "fieldErrors": {},
            "pageHelp": {
                "total": 2001,
                "pageNo": 2,
                "pageSize": 2000,
                "pageCount": 2,
                "data": rows,
            },
            "result": rows,
        }
        self.assertEqual(m.sh_page(payload, d, 2, 2001), rows)
        for day, page, count in ((d, 1, 2001), (d, 2, 2000), ("2026-12-10", 2, 2001)):
            with self.assertRaises(ValueError):
                m.sh_page(payload, day, page, count)

    def test_szse_excel_must_match_date_count_unit_and_summary(self):
        d = "2017-01-04"
        data = [
            (
                "000001",
                "平安银行",
                "80,107,048",
                "3,567,811,503",
                "0",
                "837,108",
                "7,667,909",
                "3,575,479,412",
            )
        ]
        cols = {"jrrzmr": "融资买入额<br>(亿元)", "jrrzye": "融资余额<br>(亿元)"}
        meta = {"catalogid": "1837_xxpl", "subname": d, "cols": cols, "recordcount": 1}
        amounts = {"jrrzmr": "0.80", "jrrzye": "35.67"}
        tabs = [
            {
                "error": None,
                "metadata": {**meta, "tabkey": "tab1"},
                "data": [dict(amounts)],
            },
            {
                "error": None,
                "metadata": {**meta, "tabkey": "tab2"},
                "data": [dict(amounts, zqdm="000001")],
            },
        ]
        rows, info = m.sz_day(d, data, tabs)
        self.assertEqual(rows, [(d, "sz.000001", 80_107_048, 3_567_811_503, None)])
        self.assertEqual(info["buy_all_floor"], 80_000_000)
        with self.assertRaises(ValueError):
            m.sz_day("2017-01-03", data, tabs)
        with self.assertRaises(ValueError):
            m.sz_day(d, data * 2, tabs)
        with patch.dict(cols, jrrzye="融资余额(元)"), self.assertRaises(ValueError):
            m.sz_day(d, data, tabs)
        with (
            patch.dict(tabs[0]["data"][0], jrrzmr="0.79"),
            self.assertRaises(ValueError),
        ):
            m.sz_day(d, data, tabs)
        with (
            patch.dict(tabs[1]["data"][0], zqdm="000002"),
            self.assertRaises(ValueError),
        ):
            m.sz_day(d, data, tabs)

    def test_resume_without_network_and_detect_tampering(self):
        d = "2026-12-11"
        fake = json.dumps(
            [{"data": [{"example": "check"}]}, {"data": [{"example": "detail"}]}]
        ).encode()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(m, "SOURCE", Path(folder)),
            patch.object(
                m, "download", side_effect=[fake, b"PK" + 100 * b"a"]
            ) as download,
        ):
            with self.assertRaises(ValueError):
                m.resource({}, (d, "sz"))
            self.assertFalse(download.called)
            a = m.resource({}, (d, "szcheck"), fetch=True)
            b = m.resource({}, (d, "sz"), fetch=True)
            self.assertEqual(a.read_bytes(), fake)
            self.assertNotEqual(a, b)
            self.assertEqual(m.resource({}, (d, "szcheck"), fetch=True), a)
            self.assertEqual(m.resource({}, (d, "sz"), fetch=True), b)
            a.write_bytes(fake + b" ")
            with self.assertRaises(ValueError):
                m.resource({}, (d, "szcheck"), fetch=True)
            self.assertEqual(download.call_count, 2)


@unittest.skipUnless(m.MANIFEST.exists(), "本地融资研究样本尚未采集")
class StoredMargin(unittest.TestCase):
    def test_replay_public_sources(self):
        with patch.object(m, "download", side_effect=AssertionError("不得访问网络")):
            frame, audit = m.build(verify=True)
            restored, manifest = m.load_margin()
        pd.testing.assert_frame_equal(frame, restored, check_exact=True)
        self.assertEqual(audit, manifest)
        self.assertEqual(audit["summary"]["sessions"], 25)
        self.assertIn("2026-12-02", audit["summary"]["balance_alert_days"])
        self.assertEqual(frame.date.unique().tolist(), m.sessions())
        self.assertFalse(frame.duplicated(["code", "date"]).any())
        self.assertTrue(frame.repay.isna().eq(frame.code.str.startswith("sz.")).all())
        latest = frame[frame.date == "2026-12-11"].set_index("code")
        self.assertEqual(latest.loc["sz.000001", "buy"], 160_731_255)
        self.assertEqual(latest.loc["sz.000001", "balance"], 4_040_257_246)
        self.assertEqual(latest.loc["sh.688806", "repay"], 1_447_913)
        self.assertEqual(audit["days"]["2026-12-11"]["sh"]["securities"], 2020)
        self.assertEqual(audit["days"]["2026-12-11"]["sz"]["securities"], 2118)


if __name__ == "__main__":
    unittest.main()
