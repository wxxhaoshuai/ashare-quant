"""Separate paper observations. Tests never call the running application."""

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha import (
    PLAN,
    blend,
    design,
    diagnostics,
    endpoint,
    panel,
    shadow,
    storage,
    training,
    validation,
)
from alpha.common import read, write
from forward.clock_cn import shift
from test_alpha_panel import bars


class ExecutionLabels(unittest.TestCase):
    def test_both_limits_direction_and_st(self):
        f = endpoint.reason
        day = "2024-10-08"
        code = "sh.600570"
        self.assertEqual(f(code, day, 2287, 2079, False, True), "limit_up")
        self.assertEqual(f(code, day, 2287, 2079, False, False), "")
        self.assertEqual(f(code, day, 900, 1000, False, False), "limit_down")
        self.assertEqual(f(code, day, 900, 1000, False, True), "")
        self.assertEqual(f(code, day, 850, 1000, False, True), "special_price_rule")
        self.assertEqual(f(code, day, 1000, 1000, True, True), "risk_warning")
        self.assertEqual(f("sz.300001", day, 1111, 1000, False, True), "")
        self.assertEqual(f("sz.300001", day, 1200, 1000, False, True), "limit_up")
        self.assertEqual(f(code, day, np.nan, 1000, False, True), "no_open")

    def test_upper_limit_filtered_only_on_label(self):
        p = bars()
        t = 50
        p.prev[t + 1, 0] = 1000
        p.o[t + 1, 0] = 1100
        p.adj_open[t + 1, 0] = 11
        original = p.adj_open[t + 21, 0] / 11 - 1
        raw = pd.DataFrame(
            [
                {
                    "code": p.codes[0],
                    "t": t,
                    "j": 0,
                    "signal": p.days[t],
                    "execute": p.days[t + 1],
                    "gain": original,
                }
            ]
        )
        y = panel.labels(p, raw, read(PLAN))
        self.assertAlmostEqual(y.observed20.iat[0], original)
        self.assertTrue(y.y20.isna().all() and y.y5.isna().all())
        self.assertEqual(y.reject20.iat[0], "limit_up")
        self.assertEqual(y.end20.iat[0], p.days[t + 21])

    def test_whole_pool_is_identical_if_factor_is_missing(self):
        x = np.repeat(np.arange(150.0)[:, None], 2, axis=1)
        x[-30:, 0] = np.nan
        y = np.r_[np.zeros(120), np.full(30, 0.25)]
        z = validation._baskets(x, y, 0.8, 0.2)
        np.testing.assert_allclose(z["pool"], 0.05)
        self.assertAlmostEqual(z["edge"][0], -0.05)
        self.assertAlmostEqual(z["edge"][1], 0.20)

    def test_observation_trade_calendar_and_adjustment(self):
        codes = [
            "sh.600001",
            "sz.000002",
            "sh.601001",
            "sh.600003",
            "sh.600004",
            "sz.300005",
        ]
        dates = [shift(shadow.safe.SESSION, i) for i in range(6)]
        self.assertEqual(dates[-1], "2027-01-05")
        self.assertEqual(shadow.DUE[20], "2027-01-26")
        series = pd.DataFrame(
            [
                {
                    "code": code,
                    "date": day,
                    "preclose": 1000,
                    "close": 1000,
                    "open": 1000,
                    "open_active": True,
                    "isST": False,
                }
                for code in codes
                for day in dates
            ]
        )
        # A two-for-one split between t+2 and t+3 with no change in wealth.
        series.loc[series.index.isin([3, 4, 5]), ["preclose", "open", "close"]] = 500
        series.loc[5, "open"] = 525
        series.loc[6, "open"] = 1100
        series.loc[17, "open"] = 900
        series.loc[18, "isST"] = True
        series.loc[29, "open_active"] = False
        series = series.drop(index=32).sample(frac=1, random_state=5)
        y = shadow.outcome(series, codes, 5)
        self.assertAlmostEqual(y[0], 0.05)
        self.assertTrue(np.isnan(y[1:]).all())
        bad = pd.concat([series, series.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "重复"):
            shadow.outcome(bad, codes, 5)

    def test_old_records_not_reused_for_new_training(self):
        if not panel.TRAIN.exists() or not training.RECORD.exists():
            self.skipTest("本地训练归档尚未准备")
        X = pd.read_parquet(panel.TRAIN)
        X.loc[0, "d_draw_resist"] = -0.8273
        with (
            patch.object(panel, "training", return_value=X),
            self.assertRaisesRegex(ValueError, "当前训练数据"),
        ):
            training.fit(None, None)

    def test_follow_only_after_close_and_first_complete_verified_snapshot(self):
        from forward import daily

        rng = np.random.default_rng(25)
        n = 200
        codes = [f"sh.{600000 + i}" for i in range(n)]
        fac = rng.normal(size=n)
        scores = pd.DataFrame(
            {
                "code": codes,
                "industry": "A",
                "sample_factor": fac,
                **{k: rng.normal(size=n) for k in validation.CONTROLS},
                **{"member_" + k: np.arange(n) < 20 for k in blend.ARMS},
            }
        )
        dates = [shift(shadow.safe.SESSION, i) for i in range(6)]
        bars = pd.DataFrame(
            {
                "code": np.repeat(codes, 6),
                "date": dates * n,
                "open": 1000,
                "close": 1000,
                "preclose": 1000,
                "open_active": True,
                "isST": False,
            }
        )
        bars.loc[bars.date == dates[-1], "open"] += np.rint(fac * 10).astype(int)
        source = {"days": dates, "sha256": "example"}
        with (
            TemporaryDirectory() as tmp,
            patch.object(daily, "BASE", Path(tmp)),
            patch.object(shadow, "now") as now,
            patch.object(shadow, "inputs", return_value={}),
            patch.object(
                storage,
                "confirm",
                return_value={"created": "2026-12-26T22:00:00+08:00"},
            ),
            patch.object(
                shadow, "read", side_effect=lambda p: read(PLAN) if p == PLAN else {}
            ),
            patch.object(
                design, "catalog", return_value={"sample_factor": {"direction": 1}}
            ),
            patch.object(pd, "read_parquet", return_value=scores),
            patch.object(daily, "verify") as check,
            patch.object(daily, "read") as load,
        ):

            def register(day):
                write(Path(tmp) / day / "manifest.json", {})

            now.return_value = datetime.fromisoformat(dates[-1] + "T15:00:10+08:00")
            self.assertEqual(shadow.follow()[0]["status"], "need_snapshot")
            register(dates[-1])
            register(shift(dates[-1], 1))
            now.return_value = datetime.fromisoformat(dates[-1] + "T14:59:59+08:00")
            self.assertEqual([v["status"] for v in shadow.follow()], ["pending"] * 2)
            check.assert_not_called()
            load.assert_not_called()
            now.return_value = datetime.fromisoformat(
                shift(dates[-1], 1) + "T16:00:00+08:00"
            )
            load.side_effect = [
                (bars, None, {**source, "days": dates[1:]}),
                (bars, None, source),
            ]
            early, late = shadow.follow()
            self.assertEqual(early["status"], "observed")
            self.assertEqual(early["snapshot"], shift(dates[-1], 1))
            self.assertEqual(early["paired"]["sample_factor"], n)
            self.assertGreater(early["rank_ic"]["sample_factor"], 0.97)
            self.assertEqual(early["baskets"]["price"]["used"], 20)
            self.assertEqual(late["status"], "pending")
            self.assertEqual(check.call_count, 2)
            check.side_effect = ValueError("档案发生变化")
            with self.assertRaisesRegex(ValueError, "档案发生变化"):
                shadow.follow()

    def test_empty_strict_and_nonoverlapping(self):
        x = pd.DataFrame({"epoch": ["validation"], "_strict": [True]})
        y = pd.DataFrame({"end20": [""]})
        self.assertEqual(
            diagnostics.minute_strict(x, y, {}, read(PLAN)["evaluation"]), {}
        )
        cat = {"m_flow": {"family": "minute", "direction": 1}}
        self.assertEqual(
            diagnostics.minute_strict(x, y, cat, read(PLAN)["evaluation"]), {}
        )
        x = pd.DataFrame(
            {
                "code": [f"sh.{600000 + i}" for i in range(120)],
                "signal": "2026-01-09",
                "execute": "2026-01-12",
                "state": "rise",
                "industry": "A",
                "epoch": "recent",
                "_strict": True,
                "m_flow": np.arange(120),
                **{k: 0 for k in validation.CONTROLS},
            }
        )
        y = x[panel.KEYS + ["epoch"]].assign(
            end20="2026-02-09", y20=np.arange(120) / 10000
        )
        result = diagnostics.minute_strict(x, y, cat, read(PLAN)["evaluation"])
        self.assertEqual(list(result), ["recent"])
        self.assertEqual(result["recent"]["factors"]["m_flow"]["partial_n"], 1)
        events = []
        for sample in ("validation", "recent"):
            for i in range(20):
                events.append(
                    {
                        "epoch": sample,
                        "signal": f"s{i:02}",
                        "execute": f"t{i:02}",
                        "end": f"t{i + 4:02}",
                        "horizon": 20,
                        "factor": "a",
                        "residual": 0.1,
                        "spread": 0.01,
                    }
                )
        r = diagnostics.nonoverlap(pd.DataFrame(events))
        self.assertEqual(r["recent"]["signals"], ["s00", "s04", "s08", "s12", "s16"])

    def test_failed_or_edited_publication_refused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "result"
            with (
                self.assertRaisesRegex(ValueError, "未完成"),
                storage.publish(root) as scratch,
            ):
                write(scratch / "q.json", {"example": 1})
            self.assertFalse(root.exists())
            with storage.publish(root) as scratch:
                write(scratch / "q.json", {"example": 1})
                storage.seal(scratch, {"before": True})
            storage.confirm(root, {"before": True})
            with self.assertRaisesRegex(ValueError, "依赖"):
                storage.confirm(root, {"before": False})
            write(root / "other.json", {})
            with self.assertRaisesRegex(ValueError, "增删"):
                storage.confirm(root, {"before": True})


if __name__ == "__main__":
    unittest.main()
