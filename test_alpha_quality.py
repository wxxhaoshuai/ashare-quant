"""Local fixtures for transport, archival isolation, reporting units and rounding."""

import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from subprocess import CompletedProcess
from unittest.mock import call, patch

import pandas as pd

from alpha import (
    credit_review,
    credit_source,
    design,
    intraday,
    minute_review,
    refit,
    report,
    shadow,
    storage,
    training,
)
from alpha.common import read
from flow import margin


class ArchiveTests(unittest.TestCase):
    @unittest.skipUnless(
        (intraday.LIBRARY / "2025-01-03/manifest.json").is_file(), "须有分时资料"
    )
    def test_minute_check_cannot_backfill_values(self):
        _, _, history = intraday.load("2025-01-03")
        info, markets, bad = minute_review.review(history)
        self.assertEqual(info["approved"], 126)
        self.assertEqual(info["eligible"], 297)
        self.assertEqual((len(markets), len(bad)), (202, 3463))
        self.assertEqual(info["years"][0]["insufficient"], 18)
        self.assertEqual(sum(t["amount_rounded_match"] for t in info["examples"]), 2)
        self.assertEqual(info["examples"][0]["other_yuan_delta"], -96.56)
        q = pd.read_parquet(minute_review.ROOT / history["audit_file"])
        q.loc[q.reason.eq("daily_close"), "m_flow"] = 0.0
        with self.assertRaisesRegex(ValueError, "被排除"):
            minute_review.coverage(q)

    @unittest.skipUnless(
        credit_source.STAMP.exists() and credit_review.ISSUE.exists(), "须先有融资原件"
    )
    def test_exception_uses_raw_amount_in_wan_only_as_a_check(self):
        case = credit_review.verify_exception()
        self.assertEqual(case["buy"], 85_670_025)
        self.assertEqual(case["turnover"], 58_016_137.85)
        self.assertEqual(case["alternate"], 58_016_100)
        keys = [
            "signal",
            "code",
            "_credit_first",
            "_credit_last",
            "_credit_bad_buy",
            "_credit_alert",
            "epoch",
        ]
        dates = ["2024-08-30", "2024-09-06", "2024-09-13", "2024-09-20"]
        frame = pd.DataFrame(
            [
                [d, case["code"], "2024-08-26", d, True, False, "validation"]
                for d in dates
            ],
            columns=keys,
        )
        frame["_credit_gaps"] = 0
        frame["_credit_halts"] = 0
        for key in credit_review.funding.FUNDING:
            frame[key] = float("nan")
        with patch.object(credit_review, "verify_exception", return_value=case):
            note, table = credit_review.review(frame)
            self.assertEqual(note["excluded"], dates)
            self.assertEqual(table["买入占比可用"].sum(), 0)
            frame.loc[1, "f_steady"] = 0
            with self.assertRaisesRegex(ValueError, "隔离"):
                credit_review.review(frame)

    def test_mirror_uses_separate_cache_and_keeps_original_parser(self):
        prior = margin.SOURCE, margin.download
        copy = credit_source.parser()
        self.assertEqual(copy.SOURCE, credit_source.RAW)
        self.assertNotEqual(margin.SOURCE, copy.SOURCE)
        self.assertEqual((margin.SOURCE, margin.download), prior)
        dates = copy.sessions(credit_source.START, credit_source.STOP)
        self.assertEqual(len(dates), 729)
        self.assertEqual(len(set(dates)), 729)

    def test_temporary_interruption_then_complete_response(self):
        parser = credit_source.parser()
        with (
            patch.object(credit_source.subprocess, "run") as run,
            patch.object(credit_source.time, "sleep") as pause,
            redirect_stdout(StringIO()),
        ):
            run.side_effect = [
                CompletedProcess([], 18, b"partial200"),
                CompletedProcess([], 0, b"error502"),
                CompletedProcess([], 0, b"verified200"),
            ]
            self.assertEqual(
                parser.download("https://example.invalid", "ref"), b"verified"
            )
            self.assertEqual(run.call_count, 3)
            self.assertEqual(
                pause.call_args_list,
                [call(1.5), call(12), call(1.5), call(45), call(1.5)],
            )

    def test_reject_denial_redirect_and_rate_limit_without_retries(self):
        parser = credit_source.parser()
        for status in [b"401", b"403", b"404", b"429", b"302", b"206"]:
            with (
                self.subTest(status=status),
                patch.object(
                    credit_source.subprocess,
                    "run",
                    return_value=CompletedProcess([], 0, b"unusable" + status),
                ) as run,
                patch.object(credit_source.time, "sleep"),
            ):
                with self.assertRaisesRegex(RuntimeError, "请求失败"):
                    parser.download("https://example.invalid", "ref")
                self.assertEqual(run.call_count, 1)

    def test_bounded_timeouts(self):
        parser = credit_source.parser()
        with (
            patch.object(
                credit_source.subprocess,
                "run",
                return_value=CompletedProcess([], 28, b"000"),
            ) as run,
            patch.object(credit_source.time, "sleep"),
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(RuntimeError, "curl=28"),
        ):
            try:
                parser.download("https://example.invalid", "ref")
            finally:
                self.assertEqual(run.call_count, 4)


class PresentationTests(unittest.TestCase):
    @unittest.skipUnless(shadow.DETAIL.exists(), "须先有独立观察原件")
    def test_immutable_observation_exports(self):
        proof = storage.confirm(shadow.HERE, shadow.inputs())
        catalog = design.catalog(read(training.SEARCH))
        info = dict(read(shadow.DETAIL), locked=proof["created"])
        p = pd.read_parquet(shadow.TABLE)
        watch = {"info": info, "stocks": report._record(p, catalog)}
        assets = report.observation_files(watch, catalog)
        values = pd.read_csv(BytesIO(assets["alpha_values.csv"]))
        ids = pd.read_csv(BytesIO(assets["alpha_observation.csv"]))
        self.assertEqual(values.shape, (300, 52))
        self.assertEqual(values["证券"].tolist(), p.code.tolist())
        self.assertEqual(ids["证券"].tolist(), p.code.tolist())
        for key, spec in catalog.items():
            pd.testing.assert_series_equal(
                values[key + " · " + spec["name"]].astype(float),
                p[key].astype(float),
                check_names=False,
                rtol=1e-10,
                atol=1e-14,
            )
        for arm, name in report.blend.ARMS.items():
            pd.testing.assert_series_equal(
                ids[name + "名次"], p["rank_" + arm], check_names=False
            )
            pd.testing.assert_series_equal(
                ids[name + "独立观察入组"], p["member_" + arm], check_names=False
            )
        self.assertTrue(
            p.loc[p._credit_alert, ["f_balance", "f_joint"]].isna().all().all()
        )
        with self.assertRaisesRegex(ValueError, "不完整"):
            report.observation_files({**watch, "info": dict(info, trade=True)}, catalog)

    def test_refit_requires_exact_sample_and_model_identity(self):
        self.assertEqual(
            refit.compare([1, 2], [1.0, 2.0], "demo"), {"rows": 2, "max_error": 0}
        )
        for bad in [[1], [1, 2.000000000001], [1, float("nan")], [[1, 2]]]:
            with self.assertRaisesRegex(ValueError, "未逐项复现"):
                refit.compare(bad, [1, 2], "demo")
        if report.TREES.exists():
            evidence = report.tree_proof()
            evidence["runs"][1]["models"]["price"]["observation"]["max_error"] = 0.00001
            with (
                patch.object(report, "read", return_value=evidence),
                self.assertRaisesRegex(ValueError, "复训复核失败"),
            ):
                report.tree_proof()

    def test_boundary_uses_account_gate_not_rounded_pct(self):
        row = {
            "open_dd": 0.25,
            "open_within": True,
            "upper": 0.25000001,
            "upper_within": False,
        }
        self.assertEqual(report.drawdown(row), "25.00%（合格）")
        self.assertEqual(report.drawdown(row, True), "25.00%（超限）")
        self.assertEqual(report.drawdown({"open_dd": 0.178}), "17.80%")
        self.assertEqual(report.percent(None), "—")
        self.assertEqual(report.percent(-0.011), "−1.10%")

    def test_export_preserves_numeric_signs_and_escapes_formula_text(self):
        data = [
            {"名称": t, "比例": -0.02, "金额": -30.51}
            for t in ["+x", " =1", "-甲", "@乙", "普通名称"]
        ]
        x = pd.read_csv(BytesIO(report.csv(data)))
        self.assertEqual(
            x["名称"].tolist(), ["'+x", "' =1", "'-甲", "'@乙", "普通名称"]
        )
        self.assertTrue((x["比例"] == -0.02).all() and (x["金额"] == -30.51).all())


if __name__ == "__main__":
    unittest.main()
