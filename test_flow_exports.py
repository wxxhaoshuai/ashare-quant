"""Exercise the actual research downloads with only CSV, JSON and integer account math."""

import csv
import json
import unittest
from pathlib import Path

from flow import OUT, REPORT


def table(name):
    with (REPORT / ("flow_" + name + ".csv")).open(encoding="utf-8-sig") as src:
        yield from csv.DictReader(src)


@unittest.skipUnless(
    (OUT / "exchange/complete.json").is_file()
    and (REPORT / "flow_exchange_stocks.csv").is_file(),
    "需已发布的交易所历史融资报告",
)
class PublicFlowReports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((REPORT / "flow.json").read_text())
        cls.by_code = {v["code"]: v for v in cls.data["stocks"]}
        cls.stocks = {row["代码"]: row for row in table("stocks")}

    def test_current_agrees_with_raw_and_downloaded_subset(self):
        self.assertFalse(self.data["trading_allowed"])
        self.assertNotIn("test_fixture", self.data)
        self.assertEqual(len(self.stocks), 298)
        self.assertEqual(set(self.stocks), set(self.by_code))
        both = sorted(
            [v for v in self.stocks.values() if v["两项同时偏强且复算仍高"] == "True"],
            key=lambda r: (int(r["排名"]), r["代码"]),
        )
        self.assertEqual(len(both), 9)
        self.assertEqual(both, list(table("overlap")))
        self.assertEqual(min(int(r["排名"]) for r in both), 42)
        self.assertEqual(sum(r["余额核验异常"] == "True" for r in both), 6)
        self.assertEqual(sum(r["融资余额方向"] == "余额持续增" for r in both), 0)
        for code, r in self.stocks.items():
            stock = self.by_code[code]
            self.assertLess(r["融资截至日"], r["信号日"])
            self.assertLess(r["估值截至日"], r["信号日"])
            self.assertLess(r["比较材料可用日"], r["信号日"])
            self.assertEqual(int(r["融资修正后名次"]), stock["funded_rank"])
            self.assertEqual(int(r["排名"]), stock["code_rank"])
            self.assertEqual(int(r["截至当周连续符合周数_最多13"]) > 0, stock["both"])
            raw = self.data["detail"][code]["credit"]
            self.assertEqual(len(raw), 20)
            self.assertEqual(raw[-1]["date"], r["融资截至日"])
            volume = sum(v["buy"] for v in raw)
            cash = sum(v["turnover"] for v in raw)
            self.assertEqual(volume, int(r["20日融资买入_元"]))
            self.assertAlmostEqual(
                volume / cash, float(r["融资买入占成交额比_小数"]), places=11
            )
            if r["余额核验异常"] == "True":
                self.assertEqual(r["20日余额变化_元"], "")
                self.assertEqual(r["融资余额方向"], "无法判断")

    def test_weekly_coverage_prior_week_and_dates_are_consistent(self):
        dates = [r["日期"] for r in table("exchange_source")]
        self.assertEqual(len(set(dates)), 491)
        self.assertEqual(dates, sorted(dates))
        self.assertEqual(dates[0], "2024-12-04")
        self.assertEqual(dates[-1], "2026-12-11")
        pos = dict(zip(dates, range(len(dates)), strict=True))
        signals = {}
        count = 0
        for r in table("exchange_stocks"):
            count += 1
            now = r["周信号"]
            self.assertEqual(pos[r["融资截止"]], pos[now] - 1)
            self.assertEqual(pos[r["融资起始"]], pos[now] - 20)
            self.assertLessEqual(r["融资调整拟合日"], now)
            if r["时期"] == "末周观察":
                self.assertEqual(now, dates[-1])
                self.assertFalse(r["尝试执行"])
            else:
                self.assertGreater(r["尝试执行"], now)
            valid = (
                r["融资占比方向"] != "资料不全"
                and r["剔除异常日方向"] != "资料不全"
                and r["量价方向"] != "资料不全"
            )
            for_day = signals.setdefault(now, {})
            self.assertNotIn(r["股票代码"], for_day)
            for_day[r["股票代码"]] = (r["去异常日仍满足"] == "True") if valid else None
        self.assertEqual(count, 29996)
        clock = sorted(signals)
        self.assertEqual(len(clock), 101)
        prior = max(t for t in clock if pos[t] < pos[clock[-1]] - 20)
        for code, r in self.by_code.items():
            self.assertEqual(r["prior_signal"], prior)
            state = {True: "符合", False: "未满足", None: "资料不足"}[
                signals[prior].get(code)
            ]
            self.assertEqual(state, r["prior_result"])
            visits = [signals[d].get(code) for d in clock[-13:]]
            self.assertEqual(sum(v is True for v in visits), r["weeks_both"])
            self.assertEqual(sum(v is not None for v in visits), r["weeks_known"])
            streak = 0
            for v in reversed(visits):
                if not v:
                    break
                streak += 1
            self.assertEqual(streak, r["run_weeks"])

    def test_ledger_downloads_reconcile_to_cash_and_performance(self):
        def key(r):
            return r["model"], r["pool"], r["mode"]

        series = {}
        for r in table("exchange_nav"):
            track = series.setdefault(key(r), {})
            self.assertNotIn(r["date"], track)
            track[r["date"]] = int(r["equity"])
        rows = list(table("exchange_accounts"))
        self.assertEqual(len(rows), 21)
        self.assertEqual(len(series), 21)
        for row in rows:
            nav = series[key(row)]
            self.assertEqual(len(nav), 471)
            end = nav[max(nav)]
            self.assertEqual(end, int(row["end_fen"]))
            self.assertEqual(
                end,
                100000000
                + int(row["price_fen"])
                + int(row["dividend_fen"])
                - int(row["cost_fen"]),
            )
            self.assertAlmostEqual(end / 100000000 - 1, float(row["total"]), places=11)
            self.assertEqual(
                int(row["orders"]), int(row["rejected"]) + int(row["fills"])
            )
            if row["pool"] == "learned":
                source = series["combined", "full", row["mode"]]
                self.assertEqual(
                    {k: v for k, v in nav.items() if k < row["active_from"]},
                    {k: v for k, v in source.items() if k < row["active_from"]},
                )
                self.assertEqual(
                    max(k for k in source if k < row["active_from"]), "2026-01-30"
                )

    def test_dated_constituent_change_does_not_rewrite_last_week(self):
        import pandas as pd

        rows = list(table("membership"))
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(r["公告日"] <= r["原评分日"] < r["调样日"] for r in rows))
        entered = {v["代码"] for v in rows if v["方向"] == "调入"}
        gone = {v["代码"] for v in rows if v["方向"] == "调出"}
        self.assertEqual((len(entered), len(gone)), (30, 30))
        self.assertFalse(entered & self.stocks.keys())
        self.assertTrue(all(not r["原综合名次"] for r in rows if r["代码"] in entered))
        gone_in_report = {s for s, v in self.by_code.items() if v["leaving"]}
        self.assertEqual(gone, gone_in_report)
        self.assertEqual(
            gone,
            {s for s, v in self.stocks.items() if v["调样后是否保留在指数"] == "False"},
        )
        self.assertEqual(sum(self.by_code[s]["code_rank"] <= 20 for s in gone), 1)
        self.assertFalse(any(self.by_code[s]["both"] for s in gone))
        old = set(self.by_code) | {r["code"] for r in self.data["coverage"]["excluded"]}
        self.assertEqual(len(old), 300)
        # Only this test sees the separately archived new-day list.
        archive = (
            REPORT.parent
            / "data/observations/2026-12-14/185719912874/membership.parquet"
        )
        if archive.exists():
            actual = pd.read_parquet(archive)
            self.assertTrue(actual.updateDate.eq("2026-12-14").all())
            self.assertEqual((old - gone) | entered, set(actual.code))

    def test_local_report_links_resolve(self):
        import re

        for page in (REPORT / "flow.md", REPORT.parent / "FLOW.md"):
            for href in re.findall(r"\]\(([^)]+)\)", page.read_text()):
                if not href.startswith(("https://", "#")):
                    self.assertTrue(
                        (Path(page).parent / href.split("#")[0]).is_file(), href
                    )
