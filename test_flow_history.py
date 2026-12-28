"""Causality, missing-observation and matched-pool tests for the exchange follow-up."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from flow import OUT
from flow.funding import FACTORS, basis, funding_fit, observations, window
from flow.history import before_active
from flow.history_stats import describe, weekly_results


def daily_sample():
    days = pd.date_range("2025-01-01", periods=31).strftime("%Y-%m-%d").tolist()
    codes = ["sh.600000", "sz.000002", "sh.600004", "sz.000001", "sz.000004"]
    panel = SimpleNamespace(
        t={d: i for i, d in enumerate(days)},
        days=days,
        j={c: j for j, c in enumerate(codes)},
        amount=np.ones((31, 5)) * 1000,
    )
    rows = []
    for t, d in enumerate(days):
        for j, c in enumerate(codes):
            val = [44, 50, 29, 99, 0][j]
            if t >= 24 and j == 0:
                val = 50
            rows.append(
                [c, d, val, 1_000_000 + t, val - 1 if c.startswith("sh") else None]
            )
    table = pd.DataFrame(rows, columns=["code", "date", "buy", "balance", "repay"])
    meta = {
        "days": dict.fromkeys(days),
        "summary": {"balance_alert_days": []},
        "detail_alert_yuan": 100,
    }
    return panel, codes, days, table, meta


def trial(seed=126):
    rng = np.random.default_rng(seed)
    w = 101
    n = 24
    dates = pd.date_range("2025-01-03", periods=w, freq="7D")
    d = np.repeat(dates, n)
    x = pd.DataFrame(
        {
            "signal": d.strftime("%Y-%m-%d"),
            "credit_last": (d - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "execute": (d + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
            "code": np.tile([f"sh.{600000 + i}" for i in range(n)], w),
            "industry": np.tile(np.arange(n) % 4, w),
            "t": np.repeat(np.arange(w), n) * 5,
            "sample": np.repeat(["recent"] * (w - 1) + ["snapshot"], n),
            "financing": np.tile([-1, 0, 1, 1, 0, 1, 2, 1], 3 * w),
            "label": np.tile([1, 0, 1, -1, 1, 1], 4 * w),
            "buy_share": rng.random(w * n) * 0.2,
            "share_shift": rng.normal(size=w * n) * 0.03,
            "high_blocks": rng.integers(0, 5, w * n).astype(float),
            "credit_median": 0.1,
            "alert_days": 0,
            "balance_alert": False,
            "missing_price_days": 0,
            "combined": rng.normal(size=w * n) * 0.06,
        }
    )
    x.loc[x.financing == 2, FACTORS] = np.nan
    x["missing_fin_days"] = (x.financing == 2).astype(int)
    x["previous_financing"] = x.financing
    x["sensitivity"] = x.financing
    x["confirmed_ratio"] = (x.label == 1) & (x.financing == 1)
    y = (x.buy_share.fillna(0) - 0.1) * 0.1 + rng.normal(size=w * n) * 0.018
    y[x.t >= 480] = np.nan
    return x, y


class Windows(unittest.TestCase):
    def test_archive_summary_uses_receipt_sizes_not_filenames(self):
        from unittest.mock import patch

        from flow import history_fetch as source

        days = list(range(491))
        receipts = {"one.json": {"bytes": 1041}, "two.xlsx": {"bytes": 1098}}
        with (
            patch.object(source, "spec", return_value={"from": "a", "through": "b"}),
            patch.object(source, "sessions", return_value=days),
            patch.object(source, "resources", return_value=receipts) as read,
            patch("builtins.print") as say,
        ):
            source.run()
            read.assert_called_once_with(days, fetch=False)
            say.assert_called_once_with("交易所历史原件", 2, "份", 2139, "字节")

    def test_ignore_the_signal_day_and_future_and_missing_repayment(self):
        p, codes, days, vals, meta = daily_sample()
        day = days[29]
        valid = window(p, day, codes, vals, meta)
        vals.loc[vals.date >= day, ["buy", "repay", "balance"]] = 1e13
        p.amount[29:] = 0
        pd.testing.assert_frame_equal(
            valid, window(p, day, codes, vals, meta), check_exact=True
        )
        self.assertEqual(valid.credit_first.iloc[0], days[9])
        self.assertTrue(valid.credit_last.eq(days[28]).all())
        self.assertAlmostEqual(valid.iloc[0].share_shift, 0.05 - 0.044)
        self.assertTrue(valid.balance_state.eq(1).all())
        self.assertEqual(valid.financing.tolist(), [0, 0, -1, 1, -1])
        self.assertEqual(valid.buy_share.iloc[-1], 0)
        self.assertFalse(valid.balance_checked.iloc[-1])
        self.assertTrue(valid.balance_checked.iloc[0])

    def test_many_alerts_in_a_single_block_and_suspension(self):
        p, codes, days, vals, meta = daily_sample()
        day = days[29]
        base = window(p, day, codes, vals, meta)
        meta["summary"]["balance_alert_days"] = days[9:12]
        changed = window(p, day, codes, vals, meta)
        self.assertTrue(changed.sensitivity.eq(2).all())
        pd.testing.assert_series_equal(changed.financing, base.financing)
        p.amount[27, 1] = 0
        vals = vals.loc[~(vals.code.eq(codes[0]) & vals.date.eq(days[26]))]
        a = window(p, day, codes, vals, meta)
        self.assertEqual(a.financing.iloc[:2].tolist(), [2, 2])
        self.assertTrue(a.loc[:1, FACTORS].isna().all().all())
        self.assertEqual(a.missing_fin_days.tolist(), [1, 0, 0, 0, 0])
        self.assertEqual(a.missing_price_days.tolist(), [0, 1, 0, 0, 0])

    def test_labels_do_not_enter_combination(self):
        p, codes, ds, vals, meta = daily_sample()
        sample = pd.DataFrame(
            {
                "signal": ds[23],
                "j": range(5),
                "code": codes,
                "t": 23,
                "industry": "a",
                "sample": "recent",
                "execute": ds[24],
                "price": 0.01,
                "combined": 0.02,
                "score": 62.0,
                "label": 1,
                "gain": np.arange(5),
            }
        )
        a = observations(p, sample, vals, meta)
        b = observations(p, sample.assign(gain=[-99, 3, 2, 4, 1]), vals, meta)
        self.assertNotIn("gain", a)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        self.assertTrue(a.previous_credit_last.eq(ds[21]).all())
        del meta["days"][ds[18]]
        with self.assertRaises(ValueError):
            observations(p, sample, vals, meta)

    def test_bad_price_corrupt_day_duplicate_stops(self):
        p, codes, ds, vals, meta = daily_sample()
        with self.assertRaises(ValueError):
            window(p, ds[29], codes, pd.concat([vals, vals.iloc[76:77]]), meta)
        vals.loc[76, "buy"] = 2000
        with self.assertRaises(ValueError):
            window(p, ds[29], codes, vals, meta)


@unittest.skipUnless((OUT / "funding_plan.json").exists(), "还没有融资扩展登记")
class Learning(unittest.TestCase):
    def test_weights_are_equal_by_week_and_use_only_visible_returns(self):
        x, y = trial()
        result, notes = funding_fit(x, y)
        active = next(r for r in notes if r["active"])
        cut = active["cut"]
        self.assertEqual(cut, 56 * 5)
        self.assertEqual(active["training_weeks"], 52)
        # Independent scalar ranks, unobserved rows dropped before estimating.
        X = []
        Y = []
        for t, g in x[x.t + 21 <= cut].groupby("t"):
            valid = g.financing != 2
            target = (rankdata(y.loc[g.index]) / len(g) - 0.5 - g.combined.to_numpy())[
                valid.to_numpy()
            ]
            a = g.loc[valid, FACTORS].to_numpy()
            n = len(a)
            X.append((rankdata(a, axis=0) - (n + 1) / 2) / (n * np.sqrt(n * 52)))
            Y.append(target / np.sqrt(n * 52))
        design = np.vstack([*X, np.eye(3) / np.sqrt(12)])
        fit = np.linalg.lstsq(
            design, np.r_[np.concatenate(Y), np.zeros(3)], rcond=None
        )[0]
        np.testing.assert_allclose(active["weights"], fit, atol=1e-12, rtol=0)
        zero = (x.t < cut) | x.financing.eq(2)
        np.testing.assert_array_equal(result.funded[zero], x.combined[zero])
        replaced = y.where(x.t + 21 <= cut, -y)
        alt, _ = funding_fit(x, replaced)
        pd.testing.assert_frame_equal(
            alt[x.t < cut + 20], result[x.t < cut + 20], check_exact=True
        )
        self.assertFalse(result.funded.equals(alt.funded))

    def test_missing_never_resurrects_as_zero_input_or_return(self):
        x, y = trial()
        obs, _ = funding_fit(x, y)
        data = pd.concat([x, obs], axis=1)
        info, weeks = describe(data, y)
        self.assertEqual(len(weeks), 100)
        self.assertEqual(info["coverage"]["valid_weeks"], 96)
        self.assertEqual(info["coverage"]["missing_report_only"], 3 * 100)
        self.assertFalse(weeks.tail(4).mature.any())
        self.assertTrue(weeks.tail(4).alignment_spread.isna().all())
        self.assertEqual(info["coverage"]["mature_active"], 40)
        w = (x.t == 0) & x.financing.ne(2) & x.label.eq(1)
        self.assertAlmostEqual(
            y[w & x.financing.eq(1)].mean() - y[w].mean(),
            weeks.alignment_spread.iloc[0],
        )
        self.assertTrue((basis(x)[x.financing.eq(2)] == 0).all())
        x.loc[x.financing == 2, "buy_share"] = 0.0
        with self.assertRaises(ValueError):
            basis(x)
        y.iloc[-1] = 0.1
        with self.assertRaises(ValueError):
            describe(data, y)

    def test_week_with_no_alignment_retains_missing_value(self):
        x, y = trial()
        fits, _ = funding_fit(x, y)
        x.loc[x.t == 0, "label"] = 0
        z = pd.concat([x, fits], axis=1).assign(gain=y)
        week = weekly_results(z[z.t == 0])
        self.assertTrue(week.alignment_spread.isna().all())
        self.assertEqual(week.alignment_count.iloc[0], 0)
        self.assertEqual(week.financing_count.iloc[0], 12)

    def test_different_cash_before_first_fit_is_rejected(self):
        a = {"nav": [{"date": "2025-04-01", "equity": 100}]}
        b = {"nav": [{"date": "2025-04-01", "equity": 90}]}
        with self.assertRaises(AssertionError):
            before_active(a, b, "2026-01-01")
        before_active(a, b, "2025-04-01")


@unittest.skipUnless((OUT / "exchange/complete.json").exists(), "历史融资原件仍在汇集")
class FullExchangeRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from flow.history import review_history

        cls.h = review_history()

    def test_coverage_and_information_timing(self):
        obs = self.h["predictions"]
        factors = self.h["coefficients"]
        w = self.h["weekly"]
        self.assertEqual(
            obs["sample"].value_counts().to_dict(), {"recent": 29698, "snapshot": 298}
        )
        self.assertEqual(len(w), 100)
        self.assertEqual(int((w.mature > 0).sum()), 96)
        self.assertEqual(int(w.mature.sum()), 28449)
        self.assertEqual(int(w.available.sum()), 29698)
        self.assertTrue((obs.credit_last < obs.signal).all())
        self.assertTrue((obs.previous_credit_last < obs.credit_last).all())
        self.assertFalse({"rank_label", "gain", "profit_delta"} & set(obs))
        self.assertTrue(
            (
                obs.loc[obs.financing.eq(2), "funded"]
                == obs.loc[obs.financing.eq(2), "combined"]
            ).all()
        )
        self.assertTrue(
            all(
                r["last_target"] is None or r["last_target"] <= r["cut"]
                for r in factors
            )
        )
        self.assertTrue((w.complete >= w.high).all() and (w.high >= w.both).all())
        self.assertTrue(w.high.ge(20).all())
        self.assertTrue(obs[obs["sample"] == "snapshot"].execute.eq("").all())
        last = obs[obs["sample"] == "snapshot"]
        self.assertEqual(
            (
                last.financing.eq(1).sum(),
                last.label.eq(1).sum(),
                last.confirmed_ratio.sum(),
            ),
            (120, 40, 9),
        )
        self.assertEqual(
            len(w[w.active]), self.h["effects"]["coverage"]["active_weeks"]
        )

    def test_no_silent_day_drops_and_all_scenarios(self):
        archive = self.h
        self.assertEqual(archive["note"]["source"]["sessions"], 491)
        self.assertEqual(archive["note"]["account_days"], 21 * 471)
        self.assertEqual(archive["note"]["added_accounts"], 15)
        costs = {x["mode"] for x in archive["accounts"]}
        self.assertEqual(costs, {"standard", "double", "prefunded"})
        for mode in costs:
            rows = {
                (r["model"], r["pool"]): r
                for r in archive["accounts"]
                if r["mode"] == mode
            }
            self.assertEqual(len(rows), 7)
            self.assertEqual(
                rows["combined", "full"]["active_start_fen"],
                rows["combined", "learned"]["active_start_fen"],
            )
            for (issuer, pool), v in rows.items():
                self.assertEqual(v["orders"], v["fills"] + v["rejected"])
                self.assertEqual(
                    v["net_fen"], v["price_fen"] + v["dividend_fen"] - v["cost_fen"]
                )
                self.assertEqual(v["net_fen"], v["end_fen"] - 100_000_000)
                self.assertAlmostEqual(
                    v["vs_complete"], v["total"] - rows[issuer, "complete"]["total"]
                )
                self.assertLessEqual(v["open_dd"], v["upper"])
                self.assertAlmostEqual(
                    (1 + v["period_2025"]) * (1 + v["period_2026"]) - 1, v["total"]
                )
                table = archive["nav"]
                path = table[
                    (table.model == issuer)
                    & (table.pool == pool)
                    & (table["mode"] == mode)
                ]
                self.assertEqual(len(path), 471)
                self.assertEqual(path.equity.iloc[-1], v["end_fen"])

    def test_input_outcome_separation_and_annual_pairing(self):
        archive = self.h
        weekly = archive["weekly"]
        for tag, v in archive["effects"]["effects"].items():
            actual = weekly[tag + "_spread"]
            self.assertAlmostEqual(v["avg"], actual.mean())
            self.assertEqual(v["n"], actual.count())
            self.assertEqual(v["positive"], actual.gt(0).sum())
            self.assertEqual(v["n"], sum(a["n"] for a in v["annual"].values()))
            self.assertAlmostEqual(
                v["avg"], sum(a["avg"] * a["n"] for a in v["annual"].values()) / v["n"]
            )
            self.assertTrue(actual[weekly.mature == 0].isna().all())
