"""Day deletion is descriptive and cannot promote an incomplete observation."""

import unittest
from io import BytesIO

import numpy as np
import pandas as pd

from alpha import live_panel, report, shadow
from alpha import persistence as study
from forward.clock_cn import shift


class Sensitivity(unittest.TestCase):
    def test_disjoint_both_sides_including_lagged_turnover(self):
        self.assertEqual(study.previous("2026-12-25"), "2026-11-20")
        self.assertEqual(shift("2026-12-25", -20), "2026-11-27")
        self.assertEqual(study.previous("2026-12-11"), "2026-11-06")

    def test_unknown_is_neither_rejection_nor_repetition(self):
        values = study.status([1, 1, 0, 2, 1, 0], [1, 0, 1, 1, np.nan, 2])
        self.assertEqual(values.tolist(), [1, 0, 0, -1, -1, -1])

    def test_endpoint_masks_differ_and_do_not_shift(self):
        base = np.ones((4, 20))
        active = base.astype(bool)
        credit = base * 0.1
        credit[:, 0] = [0.5, 0.3, 0.1, np.nan]
        credit[3, :] = np.nan
        bars = [base * 5, base * 2, base * 4, base * 3, base, active]
        bars[3][:, -1] = 5
        bars[4][:, -1] = 10
        prices, finance, ratio = study.omit(bars, credit, base)
        p0, _, f0 = study.omit(bars, credit, base, 0)
        pn, fn, rn = study.omit(bars, credit, base, 20)
        np.testing.assert_array_equal(p0, prices)
        np.testing.assert_array_equal(fn, finance)
        np.testing.assert_array_equal(rn, ratio)
        self.assertTrue(np.all(pn == 1) and np.all(prices != 1))
        self.assertTrue(np.isnan(rn[-1]) and np.isnan(f0[-1]))
        self.assertGreater(ratio[0], f0[0])
        self.assertTrue(active.all())
        for index in [-1, 21]:
            with self.assertRaisesRegex(ValueError, "范围"):
                study.omit(bars, credit, base, index)

    @unittest.skipUnless(shadow.TABLE.exists(), "无当周独立观察")
    def test_crosscheck_each_stock_and_date(self):
        obs = pd.read_parquet(shadow.TABLE).sort_values("code")
        summary, records = study.review(obs)
        export = pd.read_csv(BytesIO(report.csv(records))).set_index("证券")
        codes = obs.code.tolist()
        p, _, values, _ = live_panel.read()
        dates = p.days[-21:]
        codes_at = np.array([p.j[c] for c in codes])
        hi, lo, last, ref, turn, trade = [
            m[-20:, codes_at].T for m in (p.h, p.low, p.c, p.prev, p.amount, p.active)
        ]
        amounts = p.amount[-21:-1, codes_at].T
        buys = (
            values.pivot(index="code", columns="date", values="buy")
            .reindex(index=codes, columns=dates[:-1])
            .astype(float)
            .to_numpy()
        )
        known = np.isfinite(buys).all(axis=1) & (amounts > 0).all(axis=1)
        self.assertEqual(export.index.tolist(), codes)
        for d in dates:
            # Recreate both favourable flags using independent weighted sums.
            keep = (
                np.array([k != d for k in dates[1:]]) & trade.astype(bool) & (turn > 0)
            )
            money = np.where(keep, turn, 0)
            votes = np.sign(last - ref) * money
            position = money * np.divide(
                2 * last - hi - lo,
                hi - lo,
                out=np.zeros_like(money, dtype=float),
                where=hi > lo,
            )

            def pieces(a):
                return np.stack(
                    [a[:, k : k + 5].sum(axis=1) for k in range(0, 20, 5)], axis=1
                )

            good = (pieces(votes) > 1e-12 * pieces(money)) & (
                pieces(position) > 1e-12 * pieces(money)
            )
            pressure = (
                (good.sum(axis=1) >= 3)
                & good[:, -1]
                & (votes.sum(axis=1) > 1e-12 * money.sum(axis=1))
                & (position.sum(axis=1) > 1e-12 * money.sum(axis=1))
            )
            valid = known & (pieces(keep) >= 4).all(axis=1)
            use = np.array([k != d for k in dates[:-1]])
            debit = np.where(use, buys, 0)
            gross = np.where(use, amounts, 0)
            ratio = pieces(debit) / pieces(gross)
            share = debit.sum(axis=1) / gross.sum(axis=1)
            greater = ratio > np.median(ratio[known], axis=0)
            funding = (
                (greater.sum(axis=1) >= 3)
                & greater[:, -1]
                & (share > np.median(share[known]))
            )
            goods = np.select(
                [~valid, pressure & funding, pressure, funding],
                ["资料不足", "同时出现", "融资未满足", "量价未满足"],
                default="量价、融资未满足",
            )
            np.testing.assert_array_equal(goods, export["去掉" + d].to_numpy())
        self.assertEqual(summary["cases"], 21)
        self.assertEqual(summary["prior_known"], 4)
        self.assertEqual(summary["prior_both"], 0)
        self.assertEqual(summary["common_price"], ["2026-11-30"])
        self.assertEqual([x["kept"] for x in summary["pairs"]], [12, 17, 15, 12])
        self.assertEqual(summary["always"], 0)
        self.assertEqual((export["前期两项"] == "资料不足").sum(), 32)
