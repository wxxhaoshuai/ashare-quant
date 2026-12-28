"""Small offline checks using archived public data. No live database access or network."""

import gzip
import json
import shutil
from pathlib import Path
from statistics import correlation
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import session_news as news
import tuesday_brief as brief
from alpha.common import read
from audit_closing import LATER, LATER_HASH, capture
from tuesday_flow import evaluate, panel_for
from tuesday_trial import SESSION, SIGNAL


class NewsReceiptTests(TestCase):
    def setUp(self):
        self.src = news.CATALOG / "recent/20261228-165902"
        self.block = patch.object(
            news, "request", side_effect=AssertionError("禁止发起请求")
        )
        self.block.start()
        self.addCleanup(self.block.stop)

    def test_roundtrip_label_can_postdate_local_publication(self):
        data = news.verified("recent", self.src / "list.json")
        self.assertEqual(len(set(data["roster"])), 300)
        self.assertEqual(len(data["rows"]), 212)
        item = next(r for r in data["rows"] if r["id"] == "1225748083")
        self.assertEqual((item["observed"][:10], item["date"]), (SESSION, news.NEXT))
        self.assertLessEqual(item["observed"], data["through"])

    def test_missing_page_or_changed_receipt_never_fetches(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "recent"
            shutil.copytree(self.src, folder)
            root = folder / "list.json"
            tag = folder / "batch00-01.json"
            raw = tag.read_bytes()
            doc = json.loads(raw)
            doc["query"]["stock"] = "000001"
            tag.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "查询变更"):
                news.verified("recent", root)
            tag.write_bytes(raw)
            blob = tag.with_suffix(".json.gz")
            prior = blob.read_bytes()
            blob.write_bytes(gzip.compress(b"{}"))
            with self.assertRaisesRegex(ValueError, "公告原始数据"):
                news.verified("recent", root)
            blob.write_bytes(prior)
            tag.unlink()
            with self.assertRaisesRegex(ValueError, "缺少原始"):
                news.verified("recent", root)

    def test_mismatched_catalog_or_tampered_date_rejected(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "recent"
            shutil.copytree(self.src, folder)
            root = folder / "list.json"
            doc = read(root)
            doc["rows"][0]["code"] = "123456"
            root.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "公告清单"):
                news.verified("recent", root)
            doc = read(self.src / "list.json")
            doc["through"] = news.NEXT + "T00:00:00+08:00"
            root.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "公告清单"):
                news.verified("recent", root)

    def test_company_notes_reference_only_held_originals(self):
        report = read(brief.OUT.with_suffix(".json"))
        positions = report["positions"]
        results = brief.disclosures(positions)
        self.assertEqual(len(positions), 43)
        self.assertTrue(all(r["code"] in positions for r in results["rows"]))
        self.assertTrue(all(r["first_seen"] <= r["observed"] for r in results["rows"]))
        self.assertTrue(
            all(
                s["filehash"] and s["first_seen"] <= s["read"]
                for item in results["notes"]
                for s in item["sources"]
            )
        )
        lookup = {r["id"]: r for r in results["rows"]}
        self.assertEqual(lookup["1225750405"]["code"], "600036")
        self.assertEqual(lookup["1225750405"]["date"], news.NEXT)
        self.assertTrue(lookup["1225750405"]["first_seen"].startswith(SESSION))
        self.assertEqual(lookup["1225746526"]["code"], "601018")
        self.assertEqual(lookup["1225749189"]["code"], "601919")
        self.assertEqual(lookup["1225749189"]["date"], news.NEXT)
        self.assertTrue(lookup["1225749189"]["first_seen"].startswith(SESSION))
        self.assertEqual(
            results["proofs"]["recent"]["scans"][-1]["sha"],
            results["proofs"]["recent"]["sha"],
        )

    def test_attachment_path_must_match_the_article(self):
        first = self.src / "batch00-01.json"
        doc = json.loads(gzip.decompress(first.with_suffix(".json.gz").read_bytes()))[
            "announcements"
        ][0]
        receipt = read(first)
        valid = news.clean(doc, receipt)
        self.assertTrue(
            valid["url"].startswith("https://static.cninfo.com.cn/finalpage/")
        )
        for path in (
            "javascript:alert(1)",
            "//example.test/news.pdf",
            doc["adjunctUrl"] + "?origin=other",
            "finalpage/1999-01-01/0000000000.PDF",
        ):
            with self.assertRaisesRegex(ValueError, "附件"):
                news.clean({**doc, "adjunctUrl": path}, receipt)

    def test_publish_escapes_script_closing_tags(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "fixture"
            bad = "</script><script>alert(1)</script>"
            brief.publish({"name": bad}, target)
            self.assertEqual(read(target.with_suffix(".json"))["name"], bad)
            page = target.with_suffix(".html").read_text()
            self.assertNotIn(bad, page)
            self.assertNotIn("/*PACKAGE*/", page)


class P0RecheckTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read(news.PLAN)["plan"]
        _, src, _ = capture(LATER, LATER_HASH, cls.plan)
        cls.prices = src["sina"]

    def test_friday_reproduces_unchanged_signal_and_monday_lags(self):
        _, old = evaluate(SIGNAL, self.plan)
        self.assertEqual((old["positive"], old["both"], old["strict_pair"]), (25, 4, 0))
        table, now = evaluate(SESSION, self.plan, self.prices)
        self.assertEqual(
            (now["last"], now["start"], now["first"]),
            (SIGNAL, "2026-12-01", "2026-11-30"),
        )
        self.assertEqual(
            (now["covered"], now["eligible"], now["both"], now["strict_pair"]),
            (299, 299, 5, 0),
        )
        leaders = table.loc[["sh.603256", "sz.301377", "sz.301200"]]
        self.assertTrue((leaders.label == -1).all())
        self.assertTrue(
            (leaders[["p1", "p2", "p3", "p4"]].eq(-1).sum(axis=1) == 3).all()
        )
        self.assertTrue(leaders.buy_share.isna().tolist() == [True, False, False])

    def test_stale_price_incomplete_scope_and_future_rejected(self):
        names = sorted(self.plan["stocks"])
        with self.assertRaisesRegex(ValueError, "周一行情不足"):
            panel_for(SESSION, names, {})
        with self.assertRaisesRegex(ValueError, "不应向周五"):
            panel_for(SIGNAL, names, self.prices)
        code = names[0]
        prices, n, a = self.prices[code]
        with self.assertRaisesRegex(ValueError, "周一行情变化"):
            panel_for(SESSION, names, {**self.prices, code: ((0, *prices[1:]), n, a)})

    def test_breadth_volume_and_moving_averages(self):
        m = brief.market(self.prices)
        self.assertEqual((m["up"], m["down"], m["flat"]), (152, 136, 12))
        self.assertEqual((m["low"], m["high"], m["last"]), (388680, 390631, 389996))
        self.assertAlmostEqual(m["ma_fen"]["20"] / 100, 3990.418)
        self.assertAlmostEqual(m["amount_ratio"], 0.73967001118)

    def test_leader_business_group_uses_only_last_sixty_closes(self):
        codes = ["603256", "301377", "301200"]
        data = brief.comovement([{"code": code} for code in codes], self.prices)
        self.assertEqual((data["first"], data["last"]), ("2026-09-29", SESSION))
        self.assertEqual((data["down"], data["up"]), (32, 15))
        dates = [r["date"] for r in data["returns"]]
        self.assertEqual(len(dates), 60)
        self.assertEqual(dates, sorted(set(dates)))
        for p in data["pairs"]:
            x = [r[p["a"]] for r in data["returns"]]
            y = [r[p["b"]] for r in data["returns"]]
            self.assertAlmostEqual(p["correlation"], correlation(x, y))
        with self.assertRaisesRegex(ValueError, "产业链"):
            brief.comovement([{"code": code} for code in reversed(codes)], self.prices)
