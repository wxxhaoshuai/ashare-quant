"""Numerical checks on the published files, independent of HTML rendering."""

import unittest

import numpy as np
import pandas as pd

from alpha import OUT, REPORT
from alpha.common import read, sha


@unittest.skipUnless((OUT / "exports.json").exists(), "待生成八期正式文件")
class Exports(unittest.TestCase):
    def test_published_bytes_and_readiness(self):
        stamp = read(OUT / "exports.json")
        self.assertGreaterEqual(len(stamp["exports"]), 20)
        for path, expected in stamp["exports"].items():
            self.assertEqual(sha(REPORT / path), expected, path)
        self.assertIn(
            'id="alphaLink"', (REPORT / "index.html").read_text(encoding="utf-8")
        )
        self.assertEqual(sha(OUT / "r1/complete.json"), stamp["inputs"]["run"])
        self.assertEqual(
            sha(OUT / "single_observation/complete.json"),
            stamp["inputs"]["single_observation"],
        )

    def test_week_types_and_prepaid_exception(self):
        x = pd.read_csv(REPORT / "alpha_increments.csv")
        self.assertEqual(len(x), 246)
        self.assertFalse(x.duplicated(["时期", "费用假设", "因子"]).any())
        current = x.时期.eq("近期复核")
        costs = x.费用假设.ne("预留现金")
        np.testing.assert_array_equal(x.总执行周, np.where(current, 100, 152))
        np.testing.assert_array_equal(
            x.估值自然周, np.where(costs, np.where(current, 101, 152), np.nan)
        )
        self.assertTrue(x.此行参与账户与区间筛查.eq(costs).all())
        self.assertTrue(x.周对数收益差均值.notna().eq(costs).all())
        single = x[(x.因子 == "gp_02") & current & ~costs].iloc[0]
        self.assertFalse(single.此行盈利且领先并满足回撤要求)
        self.assertTrue(single.因子两段净收益和风控_仅标准与双倍)
        self.assertAlmostEqual(single.相对原价量收益率差, -0.03036047, places=8)
        self.assertFalse(x.因子联合证据.any())
        for k, view in x[costs].groupby("因子"):
            self.assertEqual(
                view.此行盈利且领先并满足回撤要求.all(),
                view.因子两段净收益和风控_仅标准与双倍.all(),
                k,
            )

    def test_annual_data_matches_balances_and_costs(self):
        z = pd.read_csv(REPORT / "alpha_annual.csv")
        self.assertEqual(len(z), 705)
        self.assertEqual(z["标识"].nunique(), 47)
        self.assertFalse(z.duplicated(["标识", "费用假设", "年份"]).any())
        np.testing.assert_allclose(
            z.期末权益元 - z.期初权益元, z.净盈亏元, atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            z.股价贡献元 + z.净分红元 - z.费用元, z.净盈亏元, atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            z.年度净收益率, z.期末权益元 / z.期初权益元 - 1, atol=1e-11, rtol=0
        )
        annual = z.groupby(["标识", "费用假设", "时期"]).年度净收益率.apply(
            lambda r: (1 + r).prod() - 1
        )
        book = pd.read_csv(REPORT / "alpha_increments.csv").set_index(
            ["因子", "费用假设", "时期"]
        )
        np.testing.assert_allclose(
            annual.reindex(book.index), book.组合净收益率, atol=1e-11, rtol=0
        )

    def test_shadow_does_not_disguise_fallback_as_selection(self):
        z = pd.read_csv(REPORT / "alpha_single_watch.csv")
        self.assertEqual(len(z), 12300)
        self.assertEqual(z.证券.nunique(), 300)
        self.assertFalse(z.duplicated(["证券", "因子"]).any())
        self.assertTrue(z.信号日.eq("2026-12-25").all())
        self.assertTrue(z.groupby("因子").单项混合观察入组.sum().eq(20).all())
        used = z.groupby("因子").本股使用单项信息.sum()
        self.assertEqual(set(used[used == 0].index), {"f_balance", "f_joint"})
        disabled = z[z.因子.isin(["f_balance", "f_joint"])]
        self.assertTrue(disabled.原价量名次.eq(disabled.单项混合名次).all())
        review = z[z.因子.eq("gp_02")]
        self.assertEqual((review.原价量观察入组 & review.单项混合观察入组).sum(), 13)
