"""Checks on the post-hoc risk diagnostic, separate from the frozen pipeline."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from alpha import OUT, REPORT
from alpha.common import read, sha
from alpha.exit_risk import trace


def quote(day, opening, *, prev=1000, close=None, active=True):
    return SimpleNamespace(
        code="sh.600000",
        date=f"2024-01-{day:02}",
        open=opening,
        preclose=prev,
        close=opening if close is None else close,
        isST=False,
        open_active=active,
    )


class ExitRisk(unittest.TestCase):
    def test_locked_two_days_then_dividend(self):
        path = [
            quote(2, 1000),
            quote(3, 900),
            quote(4, 810, prev=900),
            quote(5, 820, prev=800),
            quote(8, 710, prev=820),
        ]
        row = trace(path, -0.1, "limit_down", 1)
        self.assertEqual((row["days"], row["later"]), (2, "2024-01-05"))
        self.assertAlmostEqual(row["gross"], 0.82 * 810 / 800 - 1)
        self.assertAlmostEqual(row["difference"], 0.82 * 810 / 800 - 0.9)
        self.assertEqual(trace(path[:3], -0.1, "limit_down", 1)["outcome"], "pending")

    def test_suspension_has_no_immediate_reference(self):
        path = [quote(2, 1000), quote(3, 1000, active=False), quote(4, 990)]
        row = trace(path, np.nan, "no_open", 1)
        self.assertEqual(row["days"], 1)
        self.assertAlmostEqual(row["gross"], -0.01)
        self.assertIsNone(row["difference"])

    def test_missing_bar_cannot_be_bridged(self):
        path = [quote(2, 1000), quote(3, 900), None, quote(5, 940)]
        self.assertEqual(trace(path, -0.1, "limit_down", 1)["outcome"], "gap")
        self.assertEqual(
            trace([path[0], None, path[-1]], np.nan, "no_open", 1)["outcome"], "gap"
        )

    def test_entry_never_shifted(self):
        path = [quote(2, 1100), quote(3, 1080, prev=1100), quote(4, 1060, prev=1080)]
        self.assertEqual(
            trace(path, 1080 / 1100 - 1, "limit_up", 1)["outcome"], "entry"
        )
        self.assertIsNone(trace([None, *path[1:]], np.nan, "no_open", 1)["gross"])
        self.assertEqual(
            trace([path[0], None, path[-1]], np.nan, "no_open", 1)["outcome"], "entry"
        )

    def test_rejects_changed_clock_or_return(self):
        path = [quote(2, 1000), quote(3, 900), quote(4, 930, prev=900)]
        for reason, observed, h in [
            ("limit_up", -0.1, 1),
            ("limit_down", np.nan, 1),
            ("limit_down", 0.1, 1),
            ("limit_down", -0.1, 3),
        ]:
            with (
                self.subTest(reason=reason, observed=observed, h=h),
                self.assertRaises(ValueError),
            ):
                trace(path, observed, reason, h)


@unittest.skipUnless((REPORT / "alpha_exits.csv").exists(), "待生成退出受限复查结果")
class ExitFiles(unittest.TestCase):
    def test_inputs_unchanged_and_every_exclusion_accounted_for(self):
        root = OUT / "r1"
        labels = root / "labels.parquet"
        self.assertEqual(
            sha(labels), read(root / "complete.json")["files"][labels.name]
        )
        data = pd.read_parquet(labels)
        data = data[data.epoch.isin(["validation", "recent"]) & data.reject20.ne("")]
        view = pd.read_csv(REPORT / "alpha_exits.csv")
        self.assertTrue(data.y20.isna().all())
        self.assertEqual(len(view), 319)
        self.assertCountEqual(
            zip(data.code, data.signal, data.end20, strict=True),
            zip(view.证券, view.信号日, view.原定卖出日, strict=True),
        )
        self.assertEqual(
            view.核对结果.value_counts().to_dict(),
            {
                "入场受限": 225,
                "找到后续开盘": 79,
                "日线不完整": 13,
                "分段内未找到开盘": 2,
            },
        )
        later = view[view.后续开盘日.notna()]
        self.assertEqual(len(later), 79)
        self.assertTrue(later.买入限制.isna().all())
        self.assertTrue(later.卖出限制.notna().all())
        self.assertTrue((later.原定卖出日 < later.后续开盘日).all())
        self.assertTrue(
            (
                later.后续开盘日
                <= later.时期.map({"验证期": "2024-12-31", "近期复核": "2026-12-11"})
            ).all()
        )
        self.assertTrue(view[view.核对结果 != "找到后续开盘"].延迟毛收益率.isna().all())
        locked = view[view.毛收益率差.notna()]
        self.assertEqual(len(locked), 18)
        self.assertEqual(locked.毛收益率差.lt(0).sum(), 11)
        self.assertAlmostEqual(locked.毛收益率差.min(), -0.11301084236864045)
        np.testing.assert_allclose(
            locked.毛收益率差,
            locked.延迟毛收益率 - locked.原日跌停开盘计价毛收益率,
            rtol=0,
            atol=2e-12,
        )

    def test_originals_and_alternative_are_labeled_separately(self):
        z = pd.read_csv(REPORT / "alpha_exit_effects.csv")
        self.assertEqual(len(z), 98)
        self.assertFalse(z.duplicated(["时期", "因子"]).any())
        self.assertEqual(z.因子.nunique(), 49)
        pair = z[z.因子.eq("gp_02")].set_index("时期").loc[["验证期", "近期复核"]]
        np.testing.assert_allclose(
            pair.补入后控制后相关, [-0.01567522198, 0.03852719779], atol=1e-10
        )
        df = pd.read_parquet(OUT / "r1" / "weekly.parquet")
        df = df[(df.horizon == 20) & df.epoch.isin(["validation", "recent"])]
        expected = (
            df.rename(columns={"factor": "因子"})
            .assign(时期=df.epoch.map({"validation": "验证期", "recent": "近期复核"}))
            .groupby(["时期", "因子"])
        )
        view = z.set_index(["时期", "因子"]).sort_index()
        np.testing.assert_allclose(
            view.原控制后相关, expected.residual.mean(), atol=1e-11, equal_nan=True
        )
        np.testing.assert_allclose(
            view.原前后组差, expected.spread.mean(), atol=1e-11, equal_nan=True
        )
        np.testing.assert_array_equal(view.原控制后周数, expected.residual.count())
