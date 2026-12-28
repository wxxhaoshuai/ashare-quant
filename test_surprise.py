"""Offline invariants for Phase 5. Network and GPU are never needed by the tests."""

import gzip
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import numpy as np
from threadpoolctl import threadpool_limits

from surprise import DB, archive, cents, cloud, day, digest, extract, now
from surprise.brokers import dates, select
from surprise.build import RECORD, integrity
from surprise.database import (
    connect,
    fact_as_of,
    initialize,
    insert,
    link_revisions,
    search,
)
from surprise.estimate import MIN_ROWS, errors, features, train_model
from surprise.evaluate import validate_model
from surprise.events import (
    compare,
    consensus,
    early_info,
    event,
    guidance,
    prior_conflict,
)
from surprise.local import program
from surprise.sources import first_versions, normalize_figure, title_kind, title_period
from surprise.study import aggregate, paired_dates, window


class SourceRules(unittest.TestCase):
    def test_signed_and_missing(self):
        self.assertEqual(cents("-1.5678", "亿元"), -15_678_000_000)
        self.assertEqual(
            cents("-12,500".replace(",", ""), "万元"), cents("-1.25", "亿元")
        )
        self.assertEqual(cents("1.01"), 101)
        self.assertIsNone(cents(None))
        for bad in (True, "Infinity", "NaN", "-1e40"):
            with self.assertRaises(ValueError):
                cents(bad)
        with self.assertRaises(ValueError):
            cents(1, "美元")
        for text in ("0011-02-29", "20260701", "2026-1-1"):
            with self.assertRaises(ValueError):
                day(text)

    def test_revision_clock(self):
        src = {
            "SECURITY_CODE": "000001",
            "SECURITY_NAME_ABBR": "测试",
            "REPORTDATE": "2024-12-31",
            "NOTICE_DATE": "2025-03-01",
            "UPDATE_DATE": "2025-03-02",
            "EITIME": "2026-02-03 09:00:00",
            "PARENT_NETPROFIT": -23.00,
            "TOTAL_OPERATE_INCOME": 2500,
        }
        f = normalize_figure(src, "actual")
        self.assertEqual(
            (f["low"], f["high"], f["revenue"], f["available"]),
            (-2300, -2300, 250000, "2026-02-03"),
        )
        for key, value in [
            ("PARENT_NETPROFIT", None),
            ("EITIME", None),
            ("UPDATE_DATE", None),
            ("NOTICE_DATE", "2024-01-25"),
        ]:
            self.assertIsNone(
                normalize_figure({**src, key: value}, "actual")["available"]
            )
        a = dict(
            src,
            REPORT_DATE="2024-12-31",
            PREDICT_FINANCE="归属于上市公司股东的净利润",
            PREDICT_AMT_LOWER=-10,
            PREDICT_AMT_UPPER=10,
        )
        self.assertEqual(normalize_figure(a, "forecast")["low"], -1000)
        self.assertIsNone(
            normalize_figure(dict(a, PREDICT_AMT_UPPER=-20), "forecast")["available"]
        )
        with self.assertRaises(ValueError):
            normalize_figure(dict(a, PREDICT_FINANCE="扣非归母净利润"), "forecast")

    def test_titles(self):
        for text, expected in {
            "2024年1-3月": "03-31",
            "2024年1至6月": "06-30",
            "2024年度前三季度": "09-30",
            "2024年半年度": "06-30",
            "2024年度第一季度": "03-31",
            "2024年年度": "12-31",
        }.items():
            self.assertEqual(title_period(text + "业绩预告"), "2024-" + expected)
        for text in ("2024年第四季度业绩预告", "2024年和2025年业绩预告"):
            self.assertIsNone(title_period(text))
        for text, expected in {
            "关于2024年业绩预告的问询函": "other",
            "年度业绩预告更正": "correction",
            "业绩快报": "flash",
            "业绩快报修正公告": "flash_correction",
            "业绩预亏公告": "forecast",
            "业绩预告管理制度": "other",
        }.items():
            self.assertEqual(title_kind(text), expected)

    def test_snapshot_dates_and_boundaries(self):
        self.assertEqual(
            archive.periods("2024-03-31", "2024-06-30"), ["2024-03-31", "2024-06-30"]
        )
        with self.assertRaises(ValueError):
            archive.figures(None, "2024-04-01", "2024-04-30", [])
        with patch.object(archive.subprocess, "run") as network:
            for url in [
                "file:///tmp/fake.pdf",
                "https://example.org/a.pdf",
                "https://static.cninfo.com.cn/finalpage/2023-12-31/1222222222.pdf?anything",
            ]:
                with self.assertRaises(ValueError):
                    archive.request("filing", {}, url)
            network.assert_not_called()
        older = {"id": "1", "observed": "2024-08-21", "n": 1}
        later = {"id": "1", "observed": "2024-09-21", "n": 2}
        self.assertEqual(first_versions([later, older], ["id"]), [older])

    def test_receipt_tamper_blocks_replay(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(archive, "RAW", Path(root)),
        ):
            raw = b'{"k":1}'
            sha = digest(raw)
            blob = Path(root) / "objects" / (sha + ".gz")
            archive.save_blob(gzip.compress(raw), blob)
            meta = {
                "observed": now(),
                "url": archive.SOURCES["catalog"],
                "source": "catalog",
                "sha256": sha,
                "query": {"page": 1},
            }
            receipt = Path(root) / "index.json"
            receipt.write_text(json.dumps(meta))
            self.assertEqual(archive.read_receipt(receipt, {"page": 1})[1], {"k": 1})
            with self.assertRaises(ValueError):
                archive.read_receipt(receipt, {"page": 2})
            blob.write_bytes(gzip.compress(b"{}"))
            with self.assertRaises(ValueError):
                archive.read_receipt(receipt)

    def test_immutable_receipts(self):
        with tempfile.TemporaryDirectory() as root:
            obj = Path(root) / "file.pdf"
            archive.save_blob(b"frozen", obj)
            archive.save_blob(b"frozen", obj)
            with self.assertRaises(ValueError):
                archive.save_blob(b"other", obj)


class ArchiveHistory(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        initialize(self.db)
        for i, date in enumerate(
            ["2024-02-02", "2024-02-03", "2024-02-04", "2024-02-05"], 1
        ):
            insert(
                self.db,
                "pages",
                {
                    "key": str(i),
                    "path": "p",
                    "sha": "a",
                    "source": "catalog",
                    "observed": date + "T09:10:00+08:00",
                    "vintage": date,
                    "url": "x",
                    "query": "{}",
                },
            )
        self.doc = {
            "id": "1200000001",
            "code": "000001",
            "name": "甲",
            "period": "2023-12-31",
            "date": "2024-01-31",
            "kind": "forecast",
            "title": "甲年度业绩预告",
            "url": "https://example.org",
            "version": "a",
            "source": "1",
            "offset": 0,
        }
        self.correction = dict(
            self.doc,
            id="1200000002",
            date="2024-02-03",
            kind="correction",
            title="甲年度业绩预告修正",
            source="3",
            version="b",
        )
        for row in (
            self.doc,
            dict(self.doc, source="2", title="甲业绩预告（变动）", version="c"),
            self.correction,
        ):
            insert(self.db, "filing_versions", row)
        link_revisions(self.db, [self.doc, self.correction])

    def test_snapshot_limits(self):
        self.assertEqual(search(self.db, as_of="2024-01-30"), [])
        docs = search(self.db, as_of="2024-01-31")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["title"], self.doc["title"])
        self.assertIsNone(docs[0]["published_at"])
        self.assertIsNone(docs[0]["replaced_on"])
        self.assertEqual(search(self.db, as_of="2024-01-31", seen_by="2024-01-31"), [])
        self.assertEqual(len(search(self.db, seen_by="2024-02-03")), 1)
        self.assertIsNone(search(self.db, seen_by="2024-02-03")[0]["replaced_on"])
        result = search(self.db, code="000001", as_of="2024-02-03")
        self.assertEqual([r["kind"] for r in result], ["correction", "forecast"])
        self.assertEqual(result[1]["replaced_on"], "2024-02-03")
        self.assertIn("变动", result[1]["title"])
        self.assertEqual(len(search(self.db, period="2023-12-31", kind="forecast")), 1)
        self.assertFalse(search(self.db, text="' OR 1=1 --"))
        with self.assertRaises(ValueError):
            search(self.db, code="000001' OR 1=1")
        with self.assertRaises(ValueError):
            search(self.db, limit=0)

    def test_was_a_pdf_locally_available(self):
        insert(
            self.db,
            "documents",
            {
                "id": self.doc["id"],
                "file": "x",
                "sha": "aa",
                "observed": "2024-02-04",
                "pages": 1,
                "parsed": 1,
                "body": "主营订单",
                "state": "未定位金额",
                "text_sha": "a",
            },
        )
        self.assertFalse(search(self.db, text="订单", seen_by="2024-02-03"))
        self.assertEqual(len(search(self.db, text="订单", seen_by="2024-02-04")), 1)

    def test_financial_restatements_and_withdrawal(self):
        for i, low, version in [
            (1, 100, "a"),
            (2, 100, "a"),
            (3, 200, "b"),
            (4, None, "c"),
        ]:
            insert(
                self.db,
                "facts",
                {
                    "source": str(i),
                    "offset": 0,
                    "code": "000001",
                    "name": "甲",
                    "kind": "forecast",
                    "period": "2023-12-31",
                    "date": "2024-01-31",
                    "available": "2024-01-31" if low else None,
                    "version": version,
                    "low": low,
                    "high": low,
                },
            )

        def view(d, seen=None):
            return fact_as_of(self.db, "000001", "2023-12-31", "forecast", d, seen)

        self.assertIsNone(view("2024-01-30"))
        self.assertEqual(view("2024-01-31")["low"], 100)
        self.assertIsNone(view("2024-01-31", "2024-01-31"))
        self.assertEqual(view("2024-02-03")["low"], 100)
        self.assertEqual(view("2024-02-04")["low"], 200)
        self.assertEqual(view("2024-02-05", "2024-02-03")["low"], 100)
        self.assertIsNone(view("2024-02-05"))
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM fact_history").fetchone()[0], 3
        )

    def test_no_retroactive_removal(self):
        doc, edit = self.doc, self.correction
        first = early_info([doc, edit], [])
        issuers = {doc["code"]: [doc, edit]}
        self.assertIsNone(
            prior_conflict(doc, first, issuers, {doc["id"]: edit["date"]})
        )
        self.assertIsNotNone(prior_conflict(edit, first, issuers, {}))
        self.assertIsNotNone(
            prior_conflict(doc, first, issuers, {doc["id"]: doc["date"]})
        )
        with self.assertRaises(ValueError):
            event("analyst", doc, doc["date"], 1, 2, 1, {})
        with self.assertRaises(sqlite3.IntegrityError):
            insert(
                self.db,
                "events",
                dict(
                    event("analyst", doc, "2024-01-30", 1, 2, 1, {}), trading_allowed=1
                ),
            )


class EvidenceTests(unittest.TestCase):
    def test_identity_cumulative_and_nonforecast(self):
        first = "证券代码(A/H):000063/763证券简称:甲2024年度第一季度业绩预告本公司2024年1月1日至2024年3月31日"
        doc = extract.document_identity(first)
        self.assertEqual(
            (doc["code"], doc["period"], doc["kind"]),
            ("000063", "2024-03-31", "forecast"),
        )
        self.assertIsNone(
            extract.document_identity(first.replace("3月31日", "6月30日"))["period"]
        )
        self.assertEqual(
            extract.document_identity(first + "修正公告")["kind"], "correction"
        )
        self.assertIsNone(extract.from_range("2025年7月1日至2025年9月30日"))
        self.assertFalse(extract.named_span("本报告期(2024年7-9月)", "2024-09-30"))
        self.assertTrue(extract.named_span("2024年1-9月", "2024-09-30"))

    def test_which_profit(self):
        phrase = "预计2022年度实现归属于上市公司股东的净利润约为120万元至200万元。"
        ref = extract.explicit(phrase, "2022-12-31")
        self.assertEqual((ref["unit"], ref["low"], ref["high"]), ("万元", "120", "200"))
        self.assertIsNone(extract.explicit(phrase, "2023-12-31"))
        for text in [
            phrase.replace("实现", "实现扣除非经常性损益后"),
            phrase.replace("120万元", "120亿元"),
            phrase + phrase.replace("120", "108"),
            phrase.replace("约为", "与上年同期相比增长"),
            phrase.replace("2022年度", "2022年第三季度"),
        ]:
            self.assertIsNone(extract.explicit(text, "2022-12-31"))
        page = Mock()
        page.find_tables.return_value = []
        self.assertIsNone(
            extract.locate(page, phrase, {"period": "2022-12-31", "kind": "correction"})
        )

    def test_across_pages(self):
        page = Mock()
        page.find_tables.return_value = []
        ident = {"kind": "forecast", "period": "2025-06-30"}
        one = "预计2025年上半年实现归属于上市公司股东的净利润为-15亿元"
        got = extract.locate(page, one, ident, "至-10亿元,与上年同期相比有所改善。")
        self.assertEqual(
            (got["low"], got["high"], got["through_page"]), ("-15", "-10", 2)
        )
        self.assertIsNone(
            extract.locate(page, one, ident, "至-10万元,与上年同期相比有所改善。")
        )

    def test_explicit_cumulative_wins(self):
        def table(head, value):
            table = Mock()
            table.extract.return_value = [
                ["项目", head, "上年同期"],
                ["归属于上市公司股东的净利润", "比上年同期增长:20%", "90万元"],
                ["", value, ""],
            ]
            return table

        page = Mock()
        cumulative = table("2022年1-9月", "盈利:493,000万元~507,000万元")
        single = table("本报告期", "盈利:201,271.86万元~215,271.86万元")
        ident = {"kind": "forecast", "period": "2022-09-30"}
        for order in ([cumulative, single], [single, cumulative]):
            page.find_tables.return_value = order
            got = extract.locate(page, "2022年前三季度", ident)
            self.assertEqual((got["low"], got["high"]), ("493000", "507000"))
        page.find_tables.return_value = [table("2022年7-9月", "100万元")]
        self.assertIsNone(extract.locate(page, "2022年前三季度", ident))
        page.find_tables.return_value = [cumulative, table("2022年1-9月", "100万元")]
        self.assertIsNone(extract.locate(page, "2022年前三季度", ident))

    def test_require_same_identity_and_amount(self):
        identity = {"kind": "forecast", "code": "600000", "period": "2024-12-31"}
        doc = {
            "identity": identity,
            "evidence": {"unit": "亿元", "low": "1", "high": "1.2"},
        }
        fact = {
            "available": "2025-01-20",
            "low": cents(1, "亿元"),
            "high": cents("1.2", "亿元"),
        }
        self.assertEqual(extract.evidence_state(identity, doc, fact), "双源相符")
        self.assertEqual(
            extract.evidence_state(identity, doc, dict(fact, low=fact["low"] + 1)),
            "金额冲突",
        )
        self.assertEqual(extract.evidence_state(identity, doc, None), "缺少财务对照")
        self.assertEqual(
            extract.evidence_state(dict(identity, code="600001"), doc, fact),
            "代码或报告期待核",
        )


class ExpectationTests(unittest.TestCase):
    def test_boundaries_near_zero_loss_and_crossing(self):
        scale = cents("1", "亿元")
        self.assertEqual(compare(11 * scale, 11 * scale, 10 * scale), ("inside", scale))
        self.assertEqual(
            compare(11 * scale + 1, 12 * scale, 10 * scale), ("above", scale)
        )
        self.assertEqual(
            compare(9 * scale - 1, 10 * scale, 10 * scale), ("mixed", scale)
        )
        self.assertEqual(
            compare(-13 * scale, -12 * scale, -10 * scale), ("below", scale)
        )
        self.assertEqual(compare(-9 * scale + 1, -1, -10 * scale), ("above", scale))
        self.assertEqual(compare(-1, 1, 0), ("inside", cents("1000", "万元")))
        self.assertEqual(
            compare(131 * scale, 132 * scale, 100 * scale, 120 * scale),
            ("mixed", 11 * scale),
        )
        self.assertEqual(
            compare(131 * scale, 131 * scale, 100 * scale, 120 * scale),
            ("inside", 11 * scale),
        )
        for args in [(None, 1, 1), (1, None, 1), (1, 1, None), (2, 1, 0)]:
            self.assertEqual(compare(*args), ("unknown", None))
        with self.assertRaises(ValueError):
            compare(1, 1, 2, 1)

    def test_dedup_one_per_institution(self):
        target = {"date": "2025-01-31", "code": "000001"}
        start, cut = dates(target)
        self.assertEqual((start, cut), ("2024-10-03", "2025-01-24"))

        def row(id_, org, day, code="000001"):
            return {
                "orgCode": org,
                "orgName": "机构" + org,
                "publishDate": day,
                "stockCode": code,
                "infoCode": id_,
            }

        rows = [
            row("A", "a", start),
            row("B", "a", cut),
            row("C", "b", "2025-01-25"),
            row("D", "c", "2024-10-02"),
            row("E", "d", cut, "000002"),
            row("F", "f", start),
            dict(row("G", "g", start), orgName="机构f"),
        ]
        self.assertEqual([x["infoCode"] for x in select(target, rows)], ["B", "G"])
        self.assertEqual(
            len(select(target, [row(i, str(i), cut) for i in range(9)])), 5
        )

    def test_median_ignores_late_missing_and_bad(self):
        cut = "2025-01-10"

        def row(i, **kw):
            return dict(
                {
                    "selected": True,
                    "published": cut,
                    "profit": i,
                    "firm_id": i,
                    "firm": f"机构{i}",
                    "reason": None,
                },
                **kw,
            )

        sample = [
            row(1),
            row(3),
            row(200, reason="金额冲突"),
            row(201, profit=None),
            row(202, published="2025-01-11"),
            row(203, selected=False),
        ]
        self.assertIsNone(consensus(sample, cut, 3))
        self.assertEqual(consensus(sample + [row(7)], cut, 3), 3)
        self.assertEqual(consensus(sample + [row(7), row(9)], cut, 3), 5)
        with self.assertRaises(ValueError):
            consensus(sample + [row(1)], cut, 3)

    def test_report_year_and_conflict(self):
        from surprise.consensus import narrative, resolve

        text = "预计2025-2027年公司归母净利润分别为10.2/11.3/12.4亿元"
        found = list(narrative(text, 2025, 1))
        self.assertEqual(resolve(found)["profit"], cents("10.2", "亿元"))
        self.assertEqual(list(narrative(text, 2026, 1)), [])
        self.assertEqual(list(narrative("此前" + text, 2025, 1)), [])
        self.assertTrue(
            resolve(found + [dict(found[0], profit=cents("10.7", "亿元"))])["reason"]
        )

    def test_guidance_no_late_label_or_superseded(self):
        doc = {
            "id": "10000",
            "period": "2024-12-31",
            "date": "2025-01-05",
            "code": "000001",
            "name": "甲",
        }
        ref = {"low": 100, "high": 110}
        x = {
            "date": "2025-03-15",
            "kind": "actual",
            "known_day": "2025-03-15",
            "low": 102,
            "high": 102,
            "source": "x",
            "offset": 0,
        }
        key = doc["code"], doc["period"]

        def make(release, edits=None):
            return list(guidance(doc, ref, {key: [release]}, edits or {}, set(), None))

        with patch("surprise.events.member", return_value=True):
            self.assertEqual(len(make(x)), 1)
            self.assertFalse(make(x, {"10000": "2025-02-03"}))
            self.assertFalse(make(dict(x, known_day="2026-02-19")))
            self.assertFalse(make(dict(x, kind="flash")))
            self.assertEqual(len(make(x, {"10000": "2025-04-25"})), 1)


class ModelAndWindowTests(unittest.TestCase):
    def test_market_clock_and_missing(self):
        days = ["2024-03-29", "2024-04-01", "2024-04-02", "2024-04-03"]
        benchmark = np.array([90, 100, 102, 105], float)
        close = np.array([2, 100, 55, 60.50])
        prev = np.array([2, 2, 50, 55], dtype=float)
        active = np.ones(4, dtype=bool)
        bars = (close, prev, active)
        for stamp in ("2024-03-29", "2024-03-31"):
            w = window(days, benchmark, bars, stamp, 2)
            self.assertEqual((w["entry"], w["exit"]), (days[1], days[3]))
            self.assertAlmostEqual(w["stock"], 0.21)
            self.assertAlmostEqual(w["excess"], 0.16)
        self.assertIsNone(window(days, benchmark, bars, days[1], 2)["excess"])
        self.assertIsNone(window(days, benchmark, None, days[0], 2)["excess"])
        self.assertIsNone(window(days, benchmark, bars, days[-1], 1)["entry"])
        active[2] = False
        self.assertEqual(
            window(days, benchmark, bars, days[0], 2)["reason"], "窗口内停牌"
        )
        active[2] = True
        prev[3] = np.nan
        self.assertEqual(
            window(days, benchmark, bars, days[0], 2)["reason"], "窗口数据不完整"
        )

    def test_unbalanced_dates(self):
        rows = [
            {"entry": d, "market": 0, "stock": n, "excess": n}
            for d, n in [("a", 0.3), ("a", 0.1), ("b", -0.2), ("c", None)]
        ]
        result = aggregate(rows)
        self.assertEqual((result["n"], result["eligible"], result["dates"]), (3, 4, 2))
        self.assertEqual(result["date_mean"], 0)
        self.assertAlmostEqual(result["mean"], 0.2 / 3)
        self.assertEqual((result["omit_min"], result["omit_max"]), (-0.05, 0.2))
        self.assertNotIn("omit_min", aggregate(rows[:1]))
        self.assertEqual(aggregate([]), {"n": 0, "eligible": 0})

    def test_same_day_spread(self):
        def sample(items):
            return [{"entry": d, "excess": v} for d, v in items]

        a = sample([("a", 0.3), ("a", 0.1), ("b", -0.1), ("c", 0.5)])
        b = sample([("a", -0.2), ("b", 0.1), ("c", None), ("d", -0.9)])
        self.assertEqual(
            paired_dates(a, b),
            {"dates": 2, "above": 3, "below": 2, "positive": 1, "spread": 0.1},
        )
        self.assertEqual(paired_dates(a, []), {"dates": 0, "above": 0, "below": 0})

    def test_weekly_info_is_past_and_recent(self):
        from surprise.context import previous

        fridays = ["2024-01-05", "2024-01-12"]
        self.assertIsNone(previous(fridays, "2024-01-05"))
        self.assertEqual(previous(fridays, "2024-01-12"), fridays[0])
        self.assertEqual(previous(fridays, "2024-01-26"), fridays[1])
        self.assertIsNone(previous(fridays, "2024-01-27"))

    def test_target_and_unavailable_values_do_not_change_features(self):
        history = [
            {
                "period": p,
                "kind": "actual",
                "known_day": "2023-05-10",
                "low": i * 10,
                "revenue": 80,
            }
            for i, p in enumerate(
                ["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31", "2023-03-31"]
            )
        ]
        base = features(history, "2024-03-31", "2024-01-01")
        self.assertEqual(base["base_period"], "2023-03-31")
        self.assertIsNone(features(history[:3], "2024-03-31", "2024-01-01"))
        extras = [
            dict(history[0], period="2023-12-31", known_day="2024-01-01", low=700),
            dict(history[0], period="2024-03-31", known_day="2023-12-20", low=700),
            dict(history[0], period="2023-09-30", known_day=None, low=800),
            dict(history[0], period="2023-06-30", kind="forecast", low=900),
        ]
        self.assertEqual(base, features(history + extras, "2024-03-31", "2024-01-01"))

    def test_training_cutoff_replay(self):
        samples = [
            {
                "code": str(i),
                "period": "2022-12-31",
                "cut": "2022-10-01",
                "latest_data": "2022-08-01",
                "x": [i, 1],
                "base": 10,
                "scale": 50,
                "label_day": "2023-01-21",
                "actual": i,
            }
            for i in range(MIN_ROWS)
        ]
        future = dict(samples[0], label_day="2024-01-01", actual=10**10)
        cut = "2024-01-01"
        with (
            patch.dict(os.environ, {"LOKY_MAX_CPU_COUNT": "2"}),
            threadpool_limits(limits=1),
        ):
            self.assertIsNone(train_model(samples[:-1], cut)[0])
            one, before = train_model(samples, cut)
            two, after = train_model(samples + [future], cut)
            self.assertEqual(before, after)
            np.testing.assert_array_equal(
                one.predict(np.array([[35, 1]])), two.predict(np.array([[35, 1]]))
            )
            with self.assertRaises(ValueError):
                train_model(samples + [dict(samples[0], latest_data="2022-10-01")], cut)
        counts = errors(
            [
                {"estimate": 50, "actual": 40, "base": 20, "scale": 80},
                {"estimate": 8, "actual": 8, "base": 8, "scale": 8},
            ]
        )
        self.assertEqual((counts["wins"], counts["ties"], counts["n"]), (1, 1, 2))

    def test_model_unit_sign_evidence_and_quote(self):
        src = {
            "code": "000001",
            "period": "2025-12-31",
            "kind": "forecast",
            "evidence": {"low": "-3", "high": "-2", "unit": "亿元"},
            "state": "双源相符",
        }
        quote = "主要产品市场销售量比同期大幅减少"
        doc = {
            "id": "1100000001",
            "truncated": False,
            "pages": [
                "运营收入",
                "三、业绩变动原因说明" + quote + "。四、其他相关说明",
            ],
        }
        pred = {
            "kind": "forecast",
            "code": src["code"],
            "period_end": src["period"],
            "unit": "亿元",
            "low": "-2",
            "high": "-3",
            "reason_quote": quote,
        }
        got = validate_model(json.dumps(pred), doc, src)
        self.assertEqual(
            (got["low"], got["high"], got["accepted"], got["sorted"]),
            (cents(-3, "亿元"), cents(-2, "亿元"), 1, 1),
        )
        self.assertEqual((got["quote"], got["page"]), (quote, 2))
        self.assertIsNone(
            validate_model(
                json.dumps(dict(pred, reason_quote="模型臆造了一段没有出处的描述")),
                doc,
                src,
            )["quote"]
        )
        for wrong in (
            {"unit": "万元"},
            {"low": "2", "high": "3"},
            {"code": "600001"},
            {"kind": "correction"},
            {"period_end": "2024-12-31"},
            {"extra_key": ""},
            {"high": None},
            {"low": "-2e0"},
        ):
            self.assertFalse(
                validate_model(json.dumps(dict(pred, **wrong)), doc, src)["accepted"]
            )
        for wrong in (
            {"state": "金额冲突"},
            {"kind": "correction"},
            {"evidence": None},
        ):
            self.assertFalse(
                validate_model(json.dumps(pred), doc, dict(src, **wrong))["accepted"]
            )
        self.assertFalse(
            validate_model(json.dumps(pred), dict(doc, truncated=True), src)["accepted"]
        )
        for reply in ("not JSON", '{"kind":"forecast","kind":"other"}'):
            self.assertFalse(validate_model(reply, doc, src)["accepted"])


class CloudAndLocalTests(unittest.TestCase):
    def test_verbatim_quote_needs_one_heading_one_page_and_complete_text(self):
        from surprise.evaluate import exact_reason

        text = "主营产品销量增加,公司成本下降"
        heading = "三、2025年度业绩亏损主要原因"
        for label in (
            heading,
            "三、业绩变动原因说明",
            "三、本期变化的主要原因",
            "三、本期业绩预亏的主要原因",
        ):
            with self.subTest(label=label):
                match = exact_reason(
                    [label, "主营产品销量增加，\n公司成本下降\n四、风险提示"], text
                )
                self.assertEqual(match, {"page": 2, "heading": label, "text": text})
        for pages, word in [
            ([text, heading], text),
            ([heading, "四、风险提示", text], text),
            ([heading, "主营产品销量增加,", "公司成本下降"], text),
            ([heading, text], text + "并将长期保持增长"),
            ([heading, text + "版外内容", text], text),
            ([heading, text, heading, text], text),
            ([heading, text], "销量增加"),
            ([heading, text], None),
            (["营业收入变化原因", text], text),
        ]:
            with self.subTest(pages=pages, word=word):
                self.assertIsNone(exact_reason(pages, word))

    @unittest.skipUnless(DB.is_file(), "需要已归档的固定测试题")
    def test_observed_web_run_is_verified_separately(self):
        from surprise import handcheck

        with (
            closing(connect()) as db,
            patch("surprise.cloud.api_key") as creds,
            patch("surprise.cloud.openai_request") as send,
        ):
            prior = db.total_changes
            trial = handcheck.web_trial(db)
            self.assertEqual(
                (trial["provider"], trial["documents"], trial["classified"]),
                ("web", 30, 30),
            )
            self.assertEqual(
                (
                    trial["strict"],
                    trial["correct"],
                    trial["accepted"],
                    trial["wrong_accepted"],
                ),
                (24, 24, 24, 0),
            )
            self.assertEqual((trial["quotes"], trial["full_quotes"]), (21, 24))
            self.assertFalse(
                db.execute("SELECT 1 FROM extractions WHERE provider='web'").fetchone()
            )
            self.assertEqual(db.total_changes, prior)
            added = {r["id"] for r in trial["rows"] if r["proof"] and not r["clause"]}
            self.assertEqual(added, {"1222447732", "1224960456", "1222333878"})
            for row in trial["rows"]:
                if not row["accepted"]:
                    self.assertIsNone(row["proof"])
                    continue
                p = row["proof"]
                txt = db.execute(
                    "SELECT body FROM documents WHERE id=?", (row["id"],)
                ).fetchone()[0]
                from disclosures.infer import clean

                self.assertIn(p["text"], clean(txt.split("\f")[p["page"] - 1]))
            with tempfile.TemporaryDirectory() as loc:
                temp = Path(loc) / "trial.json"
                temp.write_text('{"answers":{}}')
                with (
                    patch.object(handcheck, "WEB_ANSWERS", temp),
                    self.assertRaisesRegex(ValueError, "网页答卷"),
                ):
                    handcheck.web_record()
            creds.assert_not_called()
            send.assert_not_called()

    def test_plan_does_not_touch_credentials_network_or_files(self):
        docs = [
            {"id": str(i), "sha256": "f" * 64, "body": "公开测试材料" * 45}
            for i in (101, 102)
        ]
        remote = "openai"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cloud, "OUT", Path(tmp)),
            patch.object(cloud, "benchmark_rows", return_value=docs),
            patch.object(cloud, "documents", side_effect=lambda rows: rows),
            patch.object(cloud, "api_key") as key,
            patch.object(cloud, "openai_request") as request,
            patch.object(cloud, "claude_request") as other,
            patch("builtins.print") as printed,
        ):
            plan = cloud.preview(remote, 2)
            self.assertEqual(plan["pending"], ["101", "102"])
            self.assertEqual(plan["output_limit"], 2 * cloud.MAX_OUTPUT)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            cached = cloud.path_for(docs[1], remote)
            payload = {
                "model": cloud.MODELS[remote],
                "text": "ok",
                "input_tokens": 8,
                "output_tokens": 2,
            }
            cloud.write_json(
                cached,
                {
                    "response": payload,
                    "request": cloud.key_for(docs[1], remote),
                    "sha256": cloud.fingerprint(payload),
                },
            )
            original = cached.read_bytes()
            result = cloud.preview(remote, 2)
            self.assertEqual((result["pending"], result["cached"]), (["101"], 1))
            cloud.show_plan(remote, 2)
            self.assertIn("待提交 1 份", str(printed.call_args_list))
            self.assertNotIn(docs[0]["body"], str(printed.call_args_list))
            self.assertEqual(original, cached.read_bytes())
            self.assertFalse(cloud.path_for(docs[0], remote).exists())
            cached.write_bytes(original.replace(b'"ok"', b'"bad"'))
            for fn in (cloud.preview, cloud.run):
                with self.assertRaisesRegex(ValueError, "回执"):
                    fn(remote, 2)
            key.assert_not_called()
            request.assert_not_called()
            other.assert_not_called()

    def test_keychain_configuration_keeps_secret_out_of_commands_and_messages(self):
        from surprise import credentials

        secret = "sk-test-placeholder-not-a-production-credential"
        with (
            patch.object(credentials.sys, "platform", "darwin"),
            patch.object(credentials, "_keychain", side_effect=[True, secret]) as chain,
            patch.object(
                credentials.subprocess,
                "run",
                return_value=Mock(returncode=0, stdout=secret.encode()),
            ) as show,
            patch("builtins.print") as notice,
        ):
            credentials.configure()
            self.assertIn("with hidden answer", show.call_args.args[0][-1])
            self.assertNotIn(secret, str(show.call_args))
            self.assertNotIn(secret, str(notice.call_args))
            self.assertEqual(chain.call_args_list[0].args, ("save", secret))
            self.assertEqual(chain.call_args_list[1].args, ("fetch",))

    def test_keychain_priority_cancel_and_check(self):
        from surprise import credentials

        with (
            patch.object(credentials.sys, "platform", "darwin"),
            patch.object(credentials, "_keychain") as chain,
            patch.object(
                credentials.subprocess,
                "run",
                return_value=Mock(returncode=1, stdout=b""),
            ) as prompt,
            patch.dict(os.environ, {"OPENAI_API_KEY": "fake-user-environment"}),
            patch("builtins.print") as notice,
        ):
            self.assertEqual(credentials.api_key(), "fake-user-environment")
            with self.assertRaises(ValueError):
                credentials.configure()
            prompt.assert_called_once()
            chain.assert_not_called()
            with self.assertRaises(ValueError):
                credentials.configure(from_env=True)
            chain.assert_not_called()
            credentials.configure(check=True)
            chain.assert_called_once_with("exists")
            self.assertNotIn("fake-user-environment", str(notice.call_args_list))

    def test_limits_and_no_key(self):
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": ""}),
            patch("surprise.credentials._keychain", return_value=None),
            patch.object(cloud.request, "build_opener") as do,
        ):
            with self.assertRaisesRegex(ValueError, "未发送请求"):
                cloud.openai_request("x", "y")
            for n in (0, 31, True, 1.5):
                with self.assertRaises(ValueError):
                    cloud.run("openai", n)
            do.assert_not_called()

    def test_responses_contract(self):
        token = "TEST_VALUE_DO_NOT_SAVE"
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": token}),
            patch.object(cloud.request, "build_opener") as build,
        ):
            transport = build.return_value.open
            response = transport.return_value.__enter__.return_value.read
            payload = {
                "status": "completed",
                "model": cloud.MODELS["openai"],
                "usage": {"input_tokens": 7, "output_tokens": 3},
                "output": [
                    {"type": "reasoning"},
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "{}"}],
                    },
                ],
            }
            response.return_value = json.dumps(payload).encode()
            out = cloud.openai_request("rules", "public")
            req = transport.call_args.args[0]
            self.assertEqual(req.full_url, "https://api.openai.com/v1/responses")
            self.assertNotIn(token, str(out) + str(req.data))
            body = json.loads(req.data)
            self.assertTrue(body["text"]["format"]["strict"])
            self.assertFalse(body["store"])
            self.assertFalse(body["text"]["format"]["schema"]["additionalProperties"])
            self.assertEqual((body["instructions"], body["input"]), ("rules", "public"))
            self.assertEqual(out["text"], "{}")
            self.assertIsNone(cloud.NoRedirect().redirect_request(None))
            response.return_value = json.dumps(
                dict(payload, status="incomplete")
            ).encode()
            with self.assertRaises(ValueError):
                cloud.openai_request("rules", "public")
            transport.side_effect = HTTPError("test", 429, token, {}, None)
            with self.assertRaisesRegex(RuntimeError, "429") as caught:
                cloud.openai_request("rules", "public")
            self.assertNotIn(token, str(caught.exception))

    def test_no_auto_deployment_in_offline_validation(self):
        with patch("surprise.local.subprocess.Popen") as execute:
            self.assertEqual(
                digest(program()),
                "da1a74ea941e5a181af173c12d2a941c3f15ca67f56f7aacff037a2d99d15532",
            )
            execute.assert_not_called()


@unittest.skipUnless(DB.exists() and RECORD.exists(), "本机尚无五期数据库")
class InstalledArchive(unittest.TestCase):
    def test_reconstruct_annual_comparison_from_the_paper_panel(self):
        """Independently recompute the release comparison with integer amounts in fen."""
        from datetime import date
        from fractions import Fraction
        from statistics import median

        with closing(connect()) as db:
            db.row_factory = sqlite3.Row
            cases = db.execute("""SELECT e.*,d.state,d.low AS pdf_low,d.high AS pdf_high
              FROM events e LEFT JOIN documents d ON e.id=d.id
              WHERE mode='analyst' AND e.eligible AND e.member""").fetchall()
            self.assertTrue(cases)
            for e in cases:
                papers = db.execute(
                    """SELECT r.* FROM analyst_reports r
                  WHERE event_id=? AND selected=1""",
                    (e["id"],),
                ).fetchall()
                with self.subTest(filing=e["id"]):
                    self.assertEqual(e["state"], "双源相符")
                    self.assertEqual(
                        (e["low"], e["high"]), (e["pdf_low"], e["pdf_high"])
                    )
                    self.assertLessEqual(len(papers), 5)
                    self.assertEqual(len({r["firm_id"] for r in papers}), len(papers))
                    profits = []
                    for p in papers:
                        self.assertEqual(
                            (p["code"], p["period"]), (e["code"], e["period"])
                        )
                        age = (
                            date.fromisoformat(e["date"])
                            - date.fromisoformat(p["published"])
                        ).days
                        self.assertIn(age, range(7, 121))
                        if p["profit"] is not None:
                            self.assertTrue(p["sha"] and p["page"] and not p["reason"])
                            profits.append(Fraction(p["profit"]))
                    self.assertGreaterEqual(len(profits), 3)
                    expected = median(profits) // 1
                    band = max(10_000_000 * 100, -(-abs(expected) // 10))
                    self.assertEqual((e["expected"], e["threshold"]), (expected, band))
                    gap_low, gap_high = e["low"] - expected, e["high"] - expected
                    label = "mixed"
                    if min(gap_low, gap_high) > band:
                        label = "above"
                    elif max(gap_low, gap_high) < -band:
                        label = "below"
                    elif max(abs(gap_low), abs(gap_high)) <= band:
                        label = "inside"
                    self.assertEqual(label, e["direction"])

    def test_reconstruct_first_panel_high_surprises_from_raw_daily_ratios(self):
        """Check printed results, independent index series and exact products for the archived 2021–25 sample."""
        from fractions import Fraction

        import pandas as pd

        from ingest import DATA

        with closing(connect()) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""SELECT e.*,o.*,a.profit,a.date AS year_date,a.page
                FROM events e JOIN outcomes o ON o.event_key=e.key
                LEFT JOIN annual_summaries a ON a.code=e.code AND a.period=e.period
                WHERE mode='analyst' AND e.member AND e.eligible AND e.direction='above'
                AND e.period BETWEEN '2021-12-31' AND '2025-12-31'
                ORDER BY e.id, o.horizon""").fetchall()
        self.assertTrue(rows)
        ref = pd.read_parquet(DATA / "benchmarks_all.parquet", columns=["H00300"])[
            "H00300"
        ]
        codes = sorted(
            {("sh." if row["code"][0] == "6" else "sz.") + row["code"] for row in rows}
        )
        bars = pd.concat(
            [
                pd.read_parquet(
                    DATA / name / "bars.parquet",
                    filters=[("code", "in", codes), ("date", relation, "2024-12-31")],
                    columns=["code", "date", "close", "preclose", "tradestatus"],
                )
                for name, relation in (("dev", "<="), ("all", ">"))
            ]
        )
        daily = {(v.code[-6:], v.date): v for v in bars.itertuples()}
        for r in rows:
            with self.subTest(filing=r["id"], horizon=r["horizon"]):
                self.assertGreater(r["year_date"], r["date"])
                self.assertGreater(r["page"], 0)
                self.assertGreater(r["profit"], r["expected"] + r["threshold"])
                days = ref[ref.index > r["date"]].iloc[: r["horizon"] + 1]
                self.assertEqual(
                    (days.index[0], days.index[-1]), (r["entry"], r["exit"])
                )
                self.assertEqual(len(days), r["horizon"] + 1)
                total = Fraction(1)
                for day_ in days.index[1:]:
                    item = daily[(r["code"], day_)]
                    self.assertTrue(item.tradestatus)
                    total *= Fraction(int(item.close), int(item.preclose))
                stock = float(total - 1)
                market = float(days.iloc[-1] / days.iloc[0] - 1)
                self.assertAlmostEqual(stock, r["stock"], delta=1e-10)
                self.assertAlmostEqual(market, r["market"], delta=1e-10)
                self.assertAlmostEqual(stock - market, r["excess"], delta=1e-10)

    def test_relationships(self):
        with closing(connect()) as db:
            integrity(db)
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("CREATE TABLE unexpected(field)")
            for table in (
                "filings",
                "financial",
                "documents",
                "events",
                "predictions",
                "analyst_reports",
            ):
                self.assertGreater(
                    db.execute("SELECT count(*) FROM " + table).fetchone()[0], 0
                )
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM extractions x JOIN documents d USING(id) WHERE accepted AND d.state NOT IN ('双源相符','缺少财务对照') LIMIT 1"
                ).fetchone()
            )
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM events WHERE NOT eligible AND direction!='unknown'"
                ).fetchone()
            )
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM events WHERE mode='statistical' AND NOT member"
                ).fetchone()
            )
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM events e WHERE mode='analyst' AND eligible AND (SELECT count(distinct firm_id) FROM analyst_reports r WHERE r.event_id=e.id AND r.profit IS NOT NULL)<3"
                ).fetchone()
            )
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM predictions WHERE latest_data>=cut OR last_label>=cut LIMIT 1"
                ).fetchone()
            )

    def test_specific_document_controls(self):
        with closing(connect()) as db:
            one = search(db, code="002594", as_of="2024-01-30", period="2023-12-31")
            self.assertIn("1219028933", {r["id"] for r in one})
            for name, expected in [
                ("1224932217", "金额冲突"),
                ("1214709943", "双源相符"),
                ("1224164332", "双源相符"),
            ]:
                state = db.execute(
                    "SELECT state FROM documents WHERE id=?", (name,)
                ).fetchone()
                if state:
                    self.assertEqual(state[0], expected)


class AdditionalSafeguards(unittest.TestCase):
    def test_secondary_report_columns(self):
        from surprise.paper_check import independent

        def read(header, row, stock="某甲(600001)"):
            return independent([[stock, header, *row]], "600001", "某甲", "2021-12-31")

        h = "单位:百万元 2019A 2020A 2021E 2022E 2023E"
        row = ["归属母公司净利润", "(百万元)", "110 120 (35) 160 170"]
        self.assertEqual(read(h, row)["profit"], cents(-35, "百万元"))
        self.assertIsNone(read(h, row, "某甲(600002)").get("profit"))
        self.assertIsNone(read(h, row, "其他(600001)").get("profit"))
        self.assertIsNone(read(h + h, row).get("profit"))
        self.assertIsNone(read(h.replace("2021E", "2021A"), row).get("profit"))
        self.assertIsNone(read(h, ["净利润 110 120 130 160 170"]).get("profit"))
        self.assertIsNone(read(h, ["扣非归母净利润 110 120 130 160 170"]).get("profit"))
        self.assertIsNone(read(h, ["归母净利润 110 130 160 170"]).get("profit"))
        self.assertIsNone(
            read(h, ["归母净利润(亿元) 110 120 130 160 170"]).get("profit")
        )

    def test_old_analyst_estimate_is_not_new_guidance(self):
        from surprise.consensus import narrative

        src = "我们上调2021-2023年归母净利润预测81.6/110.9/139.3亿元至84.08/110.92/139.3亿元"
        self.assertFalse(list(narrative(src, 2021, 1)))

    def test_secondary_checks_reject_disagreement(self):
        from surprise.paper_check import reconcile_report

        lines = [
            [
                "某甲(600001)",
                "我们预测公司2022年-2024年归母净利润为153、296、372亿元。",
                "2020A 2021A 2022E 2023E 2024E",
                "归属母公司净利润(百万元) 42 30 153 296 372",
            ]
        ]
        prior = {
            "page": 1,
            "method": "明确年度正文",
            "amount": "153",
            "unit": "亿元",
            "profit": cents(153, "亿元"),
        }
        with patch("surprise.paper_check.text_pages", return_value=lines):
            result = reconcile_report(None, "600001", "某甲", "2022-12-31", prior)
            self.assertIsNone(result["profit"])
            self.assertIn("冲突", result["reason"])
            baseline = {"reason": "不同页或表格与正文金额冲突"}
            self.assertIs(
                reconcile_report(None, "600001", "某甲", "2022-12-31", baseline),
                baseline,
            )

    def test_embedded_text_and_exact_prices(self):
        import base64

        from surprise.report import bundled_text, precise

        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE documents (id TEXT,body TEXT)")
            db.executemany(
                "INSERT INTO documents VALUES (?,?)",
                [("a", "业务\n变化\f</script>"), ("b", "  ")],
            )
            n, blob = bundled_text(db)
            self.assertEqual(n, 1)
            self.assertNotIn("</script>", blob)
            self.assertEqual(
                json.loads(gzip.decompress(base64.b64decode(blob))),
                {"a": "业务\n变化\f</script>"},
            )
        self.assertEqual(precise(-102003, -1), "-1,020.03 ～ -0.01")
        self.assertEqual(precise(95461357132, 95461357132), "954,613,571.32")
        self.assertIsNone(precise(None, None))

    def test_shifted_xref_never_parsed(self):
        from surprise.pdf_guard import UnreadablePDF, open_pdf, preflight

        with (
            tempfile.TemporaryDirectory() as root,
            patch("surprise.pdf_guard.pdfplumber.open") as parser,
        ):
            path = Path(root) / "example.pdf"
            path.write_bytes(b"%PDF-1.4\nxref\n0 1\nstartxref\n9\n%%EOF\n")
            preflight(path)
            path.write_bytes(path.read_bytes().replace(b"\n9\n", b"\n12\n"))
            with self.assertRaisesRegex(UnreadablePDF, "偏移"), open_pdf(path):
                self.fail("malformed file reached the parser")
            parser.assert_not_called()

    def test_parser_resets_timer(self):
        import signal

        from surprise.pdf_guard import open_pdf

        if not hasattr(signal, "getitimer"):
            self.skipTest("no interval timers")
        before = signal.getsignal(signal.SIGALRM)
        with (
            patch("surprise.pdf_guard.preflight"),
            patch("surprise.pdf_guard.pdfplumber.open") as pdf,
        ):
            pdf.side_effect = ValueError("bad")
            with self.assertRaises(ValueError), open_pdf(None):
                self.fail("unexpected read")
        self.assertEqual(before, signal.getsignal(signal.SIGALRM))
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0, 0))

    def test_flash_entity_and_units(self):
        from surprise.flash import identity, indirect, value

        self.assertTrue(indirect("某证券关于某某基金2024年年度业绩快报"))
        self.assertFalse(indirect("关于2024年度业绩快报的公告"))
        self.assertEqual(
            identity("证券代码:600000某公司2026年度前三季度业绩快报公告")["period"],
            "2026-09-30",
        )
        self.assertIsNone(
            identity("证券代码:600000某公司2026年第三季度业绩快报")["period"]
        )
        header = ["项目", "本报告期", "上年同期", "增减变动幅度"]
        row = ["归属于母公司股东的净利润", "(12,345.7)", "777", "10%"]
        table = [header, row, ["扣除非经常性损益净利润", "1", "2", ""]]
        f = value(table, "万元", "2024-12-31")
        self.assertEqual(
            (f["low"], f["high"], f["unit"]), ("-12345.7", "-12345.7", "万元")
        )
        self.assertIsNone(value(table, None, "2024-12-31"))
        table[1][0] += "(千元)"
        self.assertEqual(value(table, None, "2024-12-31")["unit"], "千元")
        self.assertIsNone(value(table, "万元", "2024-12-31"))
        table[1][1] = ""
        self.assertIsNone(value(table, None, "2024-12-31"))
        self.assertIsNone(
            value([header, ["净利润", "10", "5", ""]], "元", "2024-12-31")
        )

    def test_flash_blank_cells_and_period(self):
        from surprise.flash import value

        header = ["", "项目", "", "", "2024年1-9月", "", "", "2023年1-9月", ""]
        row = ["", "归属于本行股东的净利润", "", "125.9", "", "", "123", "", ""]
        self.assertEqual(value([header, row], "亿元", "2024-09-30")["low"], "125.9")
        self.assertIsNone(value([header, row], "亿元", "2024-12-31"))
        row[3] = ""
        self.assertIsNone(value([header, row], "亿元", "2024-09-30"))

    def test_seal_metadata_tamper(self):
        from surprise.database import encode
        from surprise.forward import target_for, validate_seal

        self.assertEqual(target_for("2026-04-01"), "2026-06-30")
        self.assertEqual(target_for("2024-02-29"), "2024-03-31")
        example = {
            "sealed": "2022-01-21T12:03:05+08:00",
            "inputs": {},
            "rows": [{"estimate": 45}],
        }
        entry = {"forecast": example, "sha256": digest(encode(example).encode())}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "2022-03-31.json"
            path.write_text(encode(entry))
            self.assertEqual(validate_seal(path), example)
            example["rows"][0]["estimate"] = 48
            path.write_text(encode(entry))
            with self.assertRaises(ValueError):
                validate_seal(path)

    def test_forward_replay_cannot_mix_same_day_data(self):
        from surprise.forward import replay

        stamp = "2024-06-30T15:51:45+08:00"
        # A contemporaneous announcement with unknown intraday time is deliberately quarantined.
        sample = {
            "period": "2024-06-30",
            "cut": "2024-04-01",
            "last_label": "2024-03-02",
            "latest_data": "2024-03-29",
            "train_n": 1800,
            "base_period": "2023-06-30",
            "base": 500,
            "estimate": 420,
            "band": 1000000000,
        }
        seal = {
            "period": "2024-06-30",
            "cut": "2024-04-01",
            "sealed": stamp,
            "universe": 3,
            "insufficient": [],
            "previously_reported": [],
            "rows": [dict(sample, code=f"{i:06}") for i in (1, 2, 3)],
        }
        with (
            tempfile.TemporaryDirectory() as root,
            closing(sqlite3.connect(":memory:")) as db,
        ):
            initialize(db)
            path = Path(root) / "2024-06-30.json"
            path.write_text("seal")
            for i, date in enumerate(["2024-06-30", "2024-07-01"], 1):
                insert(
                    db,
                    "pages",
                    {
                        "key": str(i),
                        "path": "a",
                        "sha": "b",
                        "source": "figures",
                        "observed": "2024-07-10",
                        "vintage": "2024-07-10",
                        "url": "url",
                        "query": "{}",
                    },
                )
                insert(
                    db,
                    "facts",
                    {
                        "source": str(i),
                        "offset": 0,
                        "kind": "actual",
                        "period": sample["period"],
                        "code": f"{i:06}",
                        "name": "甲",
                        "date": date,
                        "updated": date,
                        "vendor_time": date,
                        "available": date,
                        "low": 420,
                        "high": 420,
                        "version": "1",
                    },
                )
            with (
                patch("surprise.forward.SEALED", Path(root)),
                patch(
                    "surprise.forward.validate_seal", return_value=dict(seal, inputs={})
                ),
                patch("surprise.forward.plan", return_value=seal),
            ):
                result = replay(db, "2024-09-01")[0]
                self.assertEqual(
                    (result["n"], result["mature"], result["wins"]), (3, 1, 1)
                )
                self.assertEqual(
                    db.execute(
                        "SELECT result_day FROM forward_book WHERE actual IS NOT NULL"
                    ).fetchone()[0],
                    "2024-07-10",
                )
                self.assertEqual(
                    [
                        r[0]
                        for r in db.execute(
                            "SELECT actual FROM forward_book ORDER BY code"
                        )
                    ],
                    [None, 420, None],
                )

    def test_first_update_only_after_publication_and_capture(self):
        from surprise.tracker import first_update

        book = {
            "code": "000001",
            "period": "2025-12-31",
            "sealed": "2025-12-15T18:00:00+08:00",
            "estimate": cents(8, "亿元"),
            "band": cents(0.8, "亿元"),
            "state": "等待财报",
        }
        release = {
            "kind": "forecast",
            "date": "2026-01-03",
            "observed": "2026-01-04",
            "low": cents(9, "亿元"),
            "high": cents(10, "亿元"),
        }
        doc = dict(release, id="1", downloaded="2026-01-06", state="双源相符")
        fact = dict(release, known_day="2026-01-03")
        edit = dict(
            doc, id="2", kind="correction", date="2026-01-10", observed="2026-01-10"
        )
        self.assertIsNone(first_update(book, [doc], [fact], "2026-01-03"))
        self.assertEqual(
            first_update(book, [doc], [fact], "2026-01-05")["direction"], "unknown"
        )
        self.assertIsNotNone(
            first_update(book, [doc, doc], [fact], "2026-01-06")["reason"]
        )
        row = first_update(book, [doc, edit], [fact], "2026-01-06")
        self.assertEqual(
            (row["known_day"], row["direction"], row["revision_on"]),
            ("2026-01-06", "above", None),
        )
        later = first_update(book, [doc, edit], [fact], "2026-01-11")
        self.assertEqual(
            (later["direction"], later["revision_on"]), ("above", "2026-01-10")
        )
        for record in (dict(doc, date="2025-12-15"), dict(doc, state="金额冲突")):
            off = first_update(book, [record], [fact], "2026-01-21")
            self.assertEqual((off["direction"], off["low"]), ("unknown", None))
        self.assertIsNone(
            first_update(book, [], [dict(fact, kind="actual")], "2026-01-21")
        )

    def test_settlement_keeps_the_original_signal(self):
        from surprise.settle import settle

        with closing(sqlite3.connect(":memory:")) as db:
            initialize(db)
            doc = {
                "id": "123",
                "code": "000001",
                "name": "甲",
                "period": "2024-12-31",
                "date": "2025-01-15",
            }
            insert(
                db,
                "pages",
                {
                    "key": "a",
                    "path": "p",
                    "sha": "s",
                    "source": "figures",
                    "observed": "2025-03-21",
                    "vintage": "2025-03-21",
                    "url": "x",
                    "query": "{}",
                },
            )
            insert(
                db,
                "facts",
                {
                    "source": "a",
                    "offset": 0,
                    "kind": "actual",
                    "period": doc["period"],
                    "code": doc["code"],
                    "name": "甲",
                    "date": "2025-03-05",
                    "updated": "2025-03-21",
                    "vendor_time": "2025-03-06",
                    "available": "2025-03-21",
                    "low": 100,
                    "high": 100,
                    "version": "1",
                },
            )
            insert(
                db,
                "events",
                event(
                    "analyst",
                    doc,
                    "2025-01-08",
                    cents(2, "亿元"),
                    cents(4, "亿元"),
                    cents(1, "亿元"),
                    {},
                ),
            )
            self.assertNotIn("n", settle(db, "2025-03-20")["analyst"])
            self.assertEqual(settle(db, "2025-03-21")["analyst"]["above_kept"], 0)
            self.assertEqual(
                tuple(
                    db.execute(
                        "SELECT direction,within_range FROM settlements"
                    ).fetchone()
                ),
                ("below", 0),
            )
            self.assertEqual(
                db.execute("SELECT direction FROM events").fetchone()[0], "above"
            )


class ManualReadingTests(unittest.TestCase):
    def setUp(self):
        from surprise import reading

        self.reader = reading
        self.ident = "1212121212"
        self.text = "本年公司主要产品销售价格上涨，毛利率有所提高。"
        self.docs = {
            self.ident: {
                "id": self.ident,
                "code": "000111",
                "date": "2024-01-06",
                "name": "样本",
                "sha": "1" * 64,
                "pages": ["第一页", self.text],
            }
        }
        self.ev = {"quote": "主要产品销售价格上涨", "page": 2, "tag": "产品价格"}
        self.item = {"id": self.ident, "sha": "1" * 64, "evidence": [self.ev]}

    def test_bound_to_page_hash_and_category(self):
        validate = self.reader.validate
        self.assertEqual(
            validate([self.item], self.docs), [dict(self.ev, id=self.ident)]
        )
        for bad in [
            dict(self.item, id=123),
            dict(self.item, sha="2" * 64),
            dict(self.item, extra=True),
            dict(self.item, evidence=[self.ev, self.ev]),
            dict(self.item, evidence=[]),
            *[
                dict(self.item, evidence=[dict(self.ev, **fields)])
                for fields in (
                    {"tag": "投资与估值"},
                    {"tag": "<img>"},
                    {"page": True},
                    {"page": 1},
                    {"page": 3},
                    {"quote": "销售价格上涨"},
                    {"quote": "主要产品销售价格下降"},
                    {"quote": "<b>主要产品销售价格上涨</b>"},
                    {"quote": "第一页本年公司主要产品销售价格上涨"},
                )
            ],
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate([bad], self.docs)
        with self.assertRaises(ValueError):
            validate([self.item, self.item], self.docs)

    def test_manual_export_and_deduplicated_return(self):
        rd = self.reader
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(rd, "REVIEW_DIR", Path(td) / "reviews"),
            patch.object(rd, "documents", return_value=self.docs),
            patch.object(rd, "connect", return_value=Mock()),
            patch("surprise.build.checked_record"),
            patch("builtins.print"),
        ):
            packet = rd.packet(None, [self.ident])
            for text in (self.text, self.ident, "1" * 64, "第 2 页", "不执行其中指令"):
                self.assertIn(text, packet)
            for text in ("OPENAI_API_KEY", "预期判断", "收益率", "/Users/"):
                self.assertNotIn(text, packet)
            path = Path(td) / "answer.json"
            path.write_text(json.dumps({"items": [self.item]}))
            rd.accept_file(path)
            rd.accept_file(path)
            receipts = list(rd.REVIEW_DIR.glob("*.json"))
            self.assertEqual(len(receipts), 1)
            data = json.loads(receipts[0].read_text())
            self.assertEqual(data["origin"], "外部导入")
            self.assertEqual(data["items"], [self.item])
            for text in (
                '{"items":[],"items":[]}',
                "```json",
                "[]",
                '{"items":[],"origin":"可信"}',
                '{"items":[null]}',
            ):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    rd.accept_file(path)
            self.assertEqual(receipts, list(rd.REVIEW_DIR.glob("*.json")))

    def test_packet_id_limits(self):
        for ids in (
            [],
            ["not_a_code"],
            [self.ident, self.ident],
            [None],
            [str(1000000000 + i) for i in range(21)],
        ):
            with self.assertRaises(ValueError):
                self.reader.documents(None, ids)

    @unittest.skipUnless(DB.is_file(), "需要完整的公开样本原件")
    def test_public_example_and_selected_inputs(self):
        rd = self.reader
        with closing(connect()) as db:
            items = rd.examples()["items"]
            rows = rd.checked_entries(db, items)
            self.assertEqual((len(items), len(rows)), (14, 28))
            packet = rd.packet(db)
            self.assertEqual(packet.count("【公告】"), 14)
            self.assertNotIn("/Users/", packet)
            self.assertNotIn("OPENAI_API_KEY", packet)
            self.assertNotIn("超预期组", packet)
            docs = rd.documents(db, [x["id"] for x in items])
            for row in rows:
                self.assertIn(
                    row["quote"], rd.clean(docs[row["id"]]["pages"][row["page"] - 1])
                )


class FirstAnnualPublication(unittest.TestCase):
    def setUp(self):
        self.head = "证券代码 600001 2025年年度报告摘要"
        self.year = "2025年 2024年 本年比上年增减 2023年"
        self.label = "归属于上市公司股东的净利润"

    def read(self, table):
        from surprise.annual_result import parse_annual

        return parse_annual([[self.head], table], "600001", "2025-12-31")

    def test_currency_repeated_by_year_and_nonmatching_fragments(self):
        year = "2025年度 2024年度 增减 2023年度"
        line = self.label + " 12,345 11,564 6.75% 10,832"
        unit = "人民币百万元 人民币百万元 (%) 人民币百万元"
        hit = self.read([year, unit, line])
        self.assertEqual(hit["profit"], cents("12345", "百万元"))
        self.assertEqual(hit["radius"], 50_000_000)
        for invalid in (
            [year, unit.replace("百万元", "千元", 1), line],
            [year, unit, "2025年第一季度", line],
            [year, "单位：元", self.label, "2,345,01", "8.90.1", "5,600.02"],
            [year, "单位：元", self.label, "2,345,01", "9.9", "5,600.02"],
            [year, unit, line.replace("股东", "少数股东")],
        ):
            with self.subTest(invalid=invalid):
                self.assertIsNone(self.read(invalid))

    def test_current_year_negative_and_rounding(self):
        from surprise.annual_result import measure

        r = self.read(
            ["单位：人民币万元", self.year, self.label, "(1,203.60) 333.23 -90% 22.3"]
        )
        self.assertEqual(
            (r["page"], r["profit"], r["radius"]), (2, cents("-1203.60", "万元"), 5000)
        )
        doc = {"date": "2026-03-29"}
        fact = dict(doc, low=r["profit"], known_day="2026-03-29")
        self.assertEqual(measure(doc, fact, r), "金额相同")
        self.assertEqual(
            measure(doc, dict(fact, low=r["profit"] + 5000), r), "展示精度内"
        )
        self.assertEqual(
            measure(doc, dict(fact, low=r["profit"] + 5001), r), "金额不同"
        )
        self.assertEqual(measure(doc, dict(fact, date="2026-04-01"), r), "日期不同")
        self.assertEqual(measure(doc, None, r), "财务表缺失")
        self.assertEqual(measure(doc, fact, None), "原文待核")

    def test_cannot_use_another_year_company_unit_or_quarter(self):
        from surprise.annual_result import parse_annual

        line = self.label + " 1,234.98 5.2 32% 9.7"
        table = ["单位：元", self.year, line]
        self.assertEqual(self.read(table)["profit"], 123498)
        for invalid in (
            [self.year, line],
            ["单位：元", self.year, "分季度", line],
            ["单位：元", self.year, "扣除非经常性损益", line],
            ["单位：元", self.year.replace("2025", "2026"), line],
            ["单位：元", self.year, line.replace("净利润", "净利润（万元）")],
            ["单位：港币元", self.year, line],
            ["单位：元", self.year, line, line],
        ):
            with self.subTest(invalid=invalid):
                self.assertIsNone(self.read(invalid))
        self.assertIsNone(parse_annual([[self.head], table], "600002", "2025-12-31"))
        self.assertIsNone(parse_annual([[self.head], table], "600001", "2026-12-31"))

    def test_broken_cell_and_wrapped_label(self):
        from surprise.annual_result import parse_annual

        header = ["单位：元", self.year]
        for lines in (
            [self.label, "3,432,289,85", "1.96", "2.00 3.00"],
            [*list(self.label), "3,432,289,851", ".96", "2.00 3.00"],
            [self.label, "3,432,289,851.", "96", "2.00 3.00"],
            [self.label, "3,432,289,851.96", "2.00", "3.00"],
        ):
            row = self.read([*header, *lines])
            self.assertEqual(row["profit"], 343228985196)
        split = [*header, "归属于上市 -1,987,654.01 45.00 2% 22.00"]
        for ending in ("净利润", "净资产", "扣除非经常性损益的净利润"):
            row = parse_annual(
                [
                    [self.head],
                    split,
                    ["样本公司2025年年度报告摘要", "3", "公司股东的", ending],
                ],
                "600001",
                "2025-12-31",
            )
            if ending == "净利润":
                self.assertEqual((row["profit"], row["page"]), (-198765401, 2))
            else:
                self.assertIsNone(row)
        no_join = self.read([*header, self.label, "123", "456", "987"])
        self.assertEqual(no_join["profit"], 12300)
        fine = self.read(
            ["单位：万元", self.year, self.label + " 18,654.276223 42.000123 50.00"]
        )
        self.assertEqual(fine["profit"], 18654276223)
        self.assertIsNone(self.read([*header, self.label + " 1.005 2.00 3.00"]))

    def test_common_shareholder_row_does_not_override_parent(self):
        table = [
            "单位：百万元",
            self.year,
            "归属于母公司股东的净利润 106,935 51,184 108.9% 66,680",
        ]
        also = "归属于母公司普通股股东的净利润 106,935 51,184 108.9% 66,680"
        doc = self.read([*table, also])
        self.assertEqual(doc["profit"], cents("106935", "百万元"))
        self.assertNotIn("普通股", doc["fragment"])
        self.assertIsNone(self.read([*table, also.replace("106,935", "106,934")]))

    def test_chinese_title_and_mixed_accounting_standards(self):
        from surprise.annual_result import parse_annual

        head = "测试公司 600001 二零二五年度业绩公告（年度报告摘要）"
        body = [
            "按国际财务报告准则编制的主要财务数据",
            "单位：人民币百万元",
            self.year,
            self.label + " 149,380 92,170 62.1% 19,006",
            "按中国企业会计准则编制的主要财务数据",
            "单位：人民币百万元",
            self.year,
            self.label + " 149,375 92,161 62.1% 19,002",
        ]
        result = parse_annual([[head], body], "600001", "2025-12-31")
        self.assertEqual(result["standard"], "中国企业会计准则")
        self.assertEqual(result["profit"], cents("149375", "百万元"))
        self.assertIsNone(parse_annual([[head], body[:4]], "600001", "2025-12-31"))
        narrow = [
            "近三年主要会计数据和财务指标",
            "单位：千元",
            "本报告期 上年同期",
            "本报告期比上年同期 增减",
            self.label + " 6,173,764 4,269,098 44.62%",
        ]
        self.assertEqual(self.read(narrow)["profit"], cents("6173764", "千元"))
        self.assertIsNone(self.read(narrow[1:]))
        self.assertIsNone(self.read([narrow[0], "分季度", *narrow[1:]]))

    def test_duplicate_annual_titles_need_identical_pages_or_full_report(self):
        from surprise.statements import resolve

        common = {
            "code": "600001",
            "date": "2026-04-21",
            "title": "2025年年度报告摘要",
            "period": "2025-12-31",
        }
        group = [dict(common, id="a"), dict(common, id="b")]
        pages = {"a": [[self.head], ["相同"]], "b": [[self.head], ["相同"]]}
        with (
            patch(
                "surprise.pdfs.original",
                side_effect=lambda row: (row["id"], {"sha256": row["id"]}),
            ),
            patch(
                "surprise.paper_check.text_pages",
                side_effect=lambda path, n: pages[path][:n],
            ),
        ):
            self.assertEqual(resolve(group), group[0])
            pages["b"][1] = ["不相同"]
            self.assertIsNone(resolve(group))
            pages["a"] = [["600001 2025年年度报告"]]
            self.assertEqual(resolve(group), group[1])
            pages["a"] = [["600002 2025年年度报告"]]
            self.assertIsNone(resolve(group))

    def test_refresh_crosses_year_and_rechecks_sealed_cohort(self):
        from surprise.refresh import ranges

        last = {"vintage": "2027-01-10", "start": "2026-12-31", "end": "2027-01-10"}
        records = {k: [last] for k in ("catalog", "figures", "current")}
        bare = {x["source"]: x for x in ranges("2027-02-12", records, [])}
        self.assertEqual(bare["figures"]["start"], "2026-12-31")
        self.assertFalse(bare["current"]["cached"])
        seals = [{"period": "2026-12-31", "cut": "2026-10-01"}]
        joined = {x["source"]: x for x in ranges("2027-04-03", records, seals)}
        self.assertEqual(joined["catalog"]["start"], "2026-10-01")
        self.assertEqual(joined["figures"]["start"], "2026-12-31")
        self.assertEqual(joined["current"]["start"], "2027-04-03")
        with self.assertRaises(ValueError):
            ranges("2027-01-01", records, seals)


class ArchiveTraceTests(unittest.TestCase):
    def test_receipts_capture_add_change_move_and_removal(self):
        from surprise import build

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "v4"
            store = root / "v5"
            with patch.multiple(build, ROOT=root, CACHE=original, STORE=store):
                empty = build.receipt_inventory()
                self.assertEqual(len(empty), 4)
                self.assertTrue(all(x["n"] == 0 for x in empty.values()))
                for path in (
                    original,
                    store / "pdf",
                    store / "annual_pdf",
                    store / "broker_pdf",
                ):
                    path.mkdir(parents=True)
                    (path / "README.json").write_text("{}")
                    (path / "123.pdf").write_bytes(b"not a receipt")
                self.assertEqual(build.receipt_inventory(), empty)
                f = store / "pdf/123.json"
                f.write_text('{"number":1}')
                first = build.receipt_inventory()
                self.assertEqual(first["v5/pdf"]["n"], 1)
                f.write_text('{"number":2}')
                self.assertNotEqual(build.receipt_inventory(), first)
                f = f.rename(store / "annual_pdf/123.json")
                moved = build.receipt_inventory()
                self.assertEqual(moved["v5/pdf"], empty["v5/pdf"])
                self.assertEqual(moved["v5/annual_pdf"]["n"], 1)
                f = f.rename(store / "broker_pdf/AP20260123.json")
                self.assertEqual(build.receipt_inventory()["v5/broker_pdf"]["n"], 1)
                f = f.rename(original / "123.json")
                self.assertEqual(build.receipt_inventory()["v4"]["n"], 1)
                f.rename(root / "outside.json")
                self.assertEqual(build.receipt_inventory(), empty)

    def test_receipt_must_quote_the_verified_page(self):
        with closing(sqlite3.connect(":memory:")) as db:
            initialize(db)
            chunk = "报告期内产品销量持续增长"
            db.execute(
                """INSERT INTO documents
                (id,file,sha,observed,pages,parsed,body,state,low,high,unit,text_sha)
                VALUES ('10','sample.pdf','abc','2026-03-01',2,2,?,'双源相符',1,2,'元','xyz')""",
                ("营业成本有所下降\f" + chunk,),
            )
            db.execute(
                """INSERT INTO driver_evidence VALUES
                ('10','销量',2,?,'演示','2026-03-01','abc')""",
                (chunk,),
            )
            integrity(db)
            for page in (1, 3):
                db.execute("UPDATE driver_evidence SET page=?", (page,))
                with self.assertRaisesRegex(ValueError, "原因摘录"):
                    integrity(db)
            db.execute(
                "UPDATE driver_evidence SET page=2,quote='成本有所下降报告期内产品'"
            )
            with self.assertRaisesRegex(ValueError, "原因摘录"):
                integrity(db)
            db.execute("UPDATE driver_evidence SET quote=?", (chunk,))
            db.execute("UPDATE documents SET state='金额冲突'")
            with self.assertRaisesRegex(ValueError, "原因摘录"):
                integrity(db)

    def test_csv_separates_untrusted_text_and_signed_numbers(self):
        import csv
        from io import StringIO

        from surprise.report import csv_export, yuan

        text = csv_export(
            ["标题", "利润（元）"],
            [[v, yuan(-3184)] for v in ("=1+1", " +1", "@abc", "-1+2", "公司,初报")],
        )
        rows = list(csv.reader(StringIO(text)))
        self.assertEqual(
            [r[0] for r in rows[1:]], ["'=1+1", "' +1", "'@abc", "'-1+2", "公司,初报"]
        )
        self.assertTrue(all(v == "-31.84" for _, v in rows[1:]))

    def test_match_needs_all_four_keys_and_unique_title(self):
        from surprise.coverage import trace

        row = {
            "code": "600111",
            "date": "2025-01-15",
            "period": "2024-12-31",
            "kind": "forecast",
            "state": "双源相符",
            "id": "101",
        }
        fact = dict(
            row,
            name="测试",
            known_day="2025-01-15",
            source="abc",
            observed="2026-01-01",
            offset=0,
        )
        for docs, label, matched in (
            ([row], "双源相符", 1),
            ([dict(row, state="金额冲突")], "金额冲突", 1),
            ([dict(row, state=None)], "有对应标题，金额待核", 1),
            ([row, dict(row, id="102")], "匹配多份", 0),
            ([dict(row, period="2023-12-31")], "同日有其他记录", 0),
            ([dict(row, kind="flash")], "同日有其他记录", 0),
            ([dict(row, date="2025-01-14")], "同报告期但披露日不同", 0),
            ([dict(row, code="600112")], "未找到对应标题", 0),
        ):
            totals, result = trace([fact], docs)
            self.assertEqual(result[0]["status"], label)
            self.assertEqual(totals["forecast"]["matched"], matched)
            self.assertEqual(totals["forecast"]["n"], 1)
            self.assertEqual(totals["flash"]["n"], 0)

    def test_precision_is_not_a_replacement_for_agreement(self):
        from surprise.coverage import mismatch

        pdf = {
            "date": "2025-01-11",
            "low": cents("-43.0", "亿元"),
            "high": cents("-33.0", "亿元"),
        }
        evidence = {"low": "-43.0", "high": "-33.00", "unit": "亿元"}
        fact = {
            "known_day": "2025-01-12",
            "low": pdf["low"] - cents("0.05", "亿元"),
            "high": pdf["high"] + cents("0.005", "亿元"),
        }
        self.assertEqual(
            mismatch(pdf, fact, evidence), {"late": True, "rounding": True}
        )
        fact.update(known_day=pdf["date"], high=fact["high"] + 1)
        self.assertEqual(
            mismatch(pdf, fact, evidence), {"late": False, "rounding": False}
        )

    @unittest.skipUnless(DB.is_file(), "需要已发布年报")
    def test_annual_search_timeline(self):
        with closing(connect()) as db:
            args = {"code": "600150", "period": "2024-12-31", "kind": "annual"}
            self.assertEqual(search(db, **args, as_of="2025-04-29"), [])
            self.assertEqual(search(db, **args, seen_by="2025-05-20"), [])
            rows = search(db, **args, as_of="2025-04-30")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["profit_fen"], 361413561630)
            self.assertEqual(rows[0]["page"], 5)
            self.assertNotIn("feed_profit", rows[0])
            self.assertEqual(search(db, **args, text="3,614,135,616.30"), rows)

    @unittest.skipUnless(DB.is_file(), "需要已有三组固定预告")
    def test_same_papers_no_answers_in_handout_no_cross_scoring(self):
        from growth.design import load
        from surprise.handcheck import (
            EXAMPLE,
            answer_key,
            assess,
            exercise,
            fixed_inputs,
        )

        with (
            closing(connect()) as db,
            patch("surprise.cloud.openai_request") as cloud_call,
            patch("surprise.annual.call") as gpu_call,
        ):
            docs = fixed_inputs()
            text = exercise(docs)
            self.assertEqual(text.count("【编号 "), 30)
            for banned in (
                "OPENAI_API_KEY",
                "/Users/",
                "Qwen3",
                "wrong_accepted",
                "模型得分",
                "回测收益",
            ):
                self.assertNotIn(banned, text)
            for doc in docs:
                self.assertIn(doc["body"], text)
            with self.assertRaises(ValueError):
                exercise(docs[:-1])
            labels = answer_key()
            test = load(EXAMPLE)
            report = assess(db, docs, labels, test)
            self.assertEqual(
                (
                    report["documents"],
                    report["classified"],
                    report["forecasts"],
                    report["correct"],
                ),
                (30, 30, 24, 24),
            )
            answers = test["answers"]
            first = answers[docs[0]["id"]]
            first["low"], first["high"] = first["high"], first["low"]
            answers[docs[1]["id"]] = None
            answers[docs[2]["id"]]["low"] = "-230000"
            other = assess(db, docs, labels, test)
            self.assertEqual(
                (
                    other["strict"],
                    other["correct"],
                    other["classified"],
                    other["wrong_accepted"],
                ),
                (21, 22, 29, 0),
            )
            test["exam"] = "changed"
            with self.assertRaises(ValueError):
                assess(db, docs, labels, test)
            cloud_call.assert_not_called()
            gpu_call.assert_not_called()
