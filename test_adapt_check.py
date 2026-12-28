"""Adversarial boundaries for the independent adaptive allocation verifier."""

import unittest
from collections import deque
from types import SimpleNamespace

import numpy as np
import pandas as pd

from adapt import check


class ClockTests(unittest.TestCase):
    def test_same_day_is_not_yet_available_and_history_expires(self):
        def week(day):
            return check.Observation(day, "fall", (1, 0, 0, 0))

        ready = deque([week("2022-01-01")] * 156, maxlen=156)
        waiting = deque([week("2022-01-07"), week("2022-01-14"), week("2022-01-21")])
        self.assertTrue(check._advance(ready, waiting, "2022-01-14"))
        self.assertEqual(ready[-1].end, "2022-01-07")
        self.assertEqual(len(waiting), 2)
        self.assertFalse(check._advance(ready, waiting, "2022-01-15"))
        self.assertEqual(ready[-1].end, "2022-01-14")
        self.assertEqual(len(ready), 156)
        with self.assertRaisesRegex(ValueError, "尚未到期"):
            check._advance(ready, waiting, "2022-01-14")

    def test_repair_requires_confirmation_not_merely_rebound(self):
        self.assertEqual(check._state((-0.1, 0.03, 0.4, 0.12, 0.1), "stress"), "repair")
        self.assertEqual(
            check._state((-0.1, 0.03, 0.399, 0.12, 0.1), "stress"), "stress"
        )
        self.assertEqual(check._state((-0.1, 1e-13, 0.4, 0.02, 0.1), "mixed"), "mixed")
        self.assertEqual(check._state((-0.1, 0.01, 0.4, 0.02, 0.1), "mixed"), "repair")
        self.assertEqual(check._state((0.1, 0.01, 0.6, 0.12, 0.1), "stress"), "stress")
        with self.assertRaisesRegex(ValueError, "分类不符"):
            check._state((0.1, 0.01, 0.6, 0.12, 0.1), "rise")

    def test_rank_pairs_missing_and_ties(self):
        x = np.array([1, 2, 1.5, 2, 3], float)
        mat = np.column_stack([x, -x, x**2, -(x**2)])
        y = np.array([1, 2, np.nan, 2, 3])
        self.assertEqual(check._spearman(mat, y), (1, -1, 1, -1))
        y[0] = np.nan
        self.assertIsNone(check._spearman(mat, y))
        with self.assertRaisesRegex(ValueError, "没有变化"):
            check._spearman(mat, np.ones(5))

    def test_learner_minimum_and_prior(self):
        up = check.Observation("2022-01-07", "rise", (0.3, -0.3, 0, 0))
        down = check.Observation("2022-01-14", "fall", (-0.3, 0.3, 0, 0))
        self.assertEqual(check._learn([up] * 25, "rise"), (0.25,) * 4)
        ready = [up] * 13 + [down] * 13
        self.assertEqual(check._learn(ready, None), (0.25,) * 4)
        self.assertEqual(check._learn(ready, "stress"), (0.25,) * 4)
        rates = np.exp([1.0, -1.0, 0.0, 0.0])
        np.testing.assert_allclose(
            check._learn(ready, "rise"),
            0.05 + 0.8 * rates / rates.sum(),
            rtol=0,
            atol=1e-15,
        )

    def test_rounding_must_not_break_ties(self):
        middle = np.array([0.4, 0.42894760431650003, 0.5])
        saved = np.array([0.4, 0.428947604316, 0.5])
        self.assertEqual(check._rounded(saved, middle), 1)
        with self.assertRaisesRegex(ValueError, "舍入不符"):
            check._rounded(saved + 1e-12, middle)
        with self.assertRaisesRegex(ValueError, "舍入不符"):
            check._rounded(saved + 1e-15, middle)
        with self.assertRaisesRegex(ValueError, "舍入不符"):
            check._rounded(
                np.array([0.428947604316, 0.428947604317]), np.repeat(middle[1], 2)
            )


class ReturnTests(unittest.TestCase):
    def setUp(self):
        day = pd.bdate_range("2024-12-20", periods=10).strftime("%Y-%m-%d").tolist()
        a = np.full((10, 4), 1000, dtype=int)
        code = np.array(["sh.600001", "sh.600002", "sz.000003", "sh.600004"])
        panel = self.panel = SimpleNamespace(
            o=a.copy(),
            prev=a.copy(),
            c=a.copy(),
            st=a < 0,
            open_active=a > 0,
            days=day,
            codes=code,
        )
        panel.prev[3, 0] = 500
        panel.c[3:, 0] = 500
        panel.prev[4:, 0] = 500
        panel.o[3:, 0] = 500
        panel.o[6, 0] = 525
        panel.o[1, 1] = 1100
        panel.o[6, 2] = 900
        panel.open_active[1, 3] = False
        self.raw = pd.DataFrame(
            {
                "code": code,
                "t": 0,
                "j": np.arange(4),
                "signal": day[0],
                "execute": day[1],
            }
        )
        self.targets = pd.DataFrame(
            {
                "epoch": "validation",
                "end5": day[6],
                "observed5": [0.05, 1000 / 1100 - 1, -0.1, np.nan],
                "reject5": ["", "limit_up", "limit_down", "no_open"],
                "y5": [0.05, np.nan, np.nan, np.nan],
            }
        )

    def test_direction_adjustment_and_suffix(self):
        self.assertLess(check._prices(self.raw, self.targets, self.panel), 1e-15)
        self.panel.o[7:] = 1
        self.panel.prev[7:] = 800
        self.assertLess(check._prices(self.raw, self.targets, self.panel), 1e-15)
        for name, value in (
            ("end5", self.panel.days[5]),
            ("y5", 0.05),
            ("reject5", ""),
            ("observed5", 0.051),
        ):
            bad = self.targets.assign(**{name: value})
            with self.subTest(name=name), self.assertRaises(ValueError):
                check._prices(self.raw, bad, self.panel)

    def test_segment_cutoff(self):
        day = self.panel.days
        raw = self.raw.assign(signal=day[2], execute=day[3], t=2)
        targets = self.targets.assign(end5="", observed5=np.nan, y5=np.nan, reject5="")
        self.assertEqual(check._prices(raw, targets, self.panel), 0.0)
        with self.assertRaisesRegex(ValueError, "跨越"):
            check._prices(raw, targets.assign(end5=day[8]), self.panel)
        with self.assertRaisesRegex(ValueError, "回报"):
            check._prices(raw, targets.assign(observed5=0.01), self.panel)

    def test_open_restrictions_and_rounding(self):
        def check_side(buy):
            return check._reasons(
                np.array(
                    [
                        "sh.600001",
                        "sh.600002",
                        "sz.300003",
                        "sz.300004",
                        "sh.688001",
                        "sh.688002",
                    ]
                ),
                np.array(
                    [
                        "2019-01-02",
                        "2019-01-02",
                        "2020-08-23",
                        "2020-08-24",
                        "2024-12-25",
                        "2024-12-25",
                    ]
                ),
                np.array([1106, 1005, 1100, 1100, 800, 1201]),
                np.array([1005, 1005, 1000, 1000, 1000, 1000]),
                np.array([False, True, False, False, False, False]),
                buy,
            ).tolist()

        self.assertEqual(
            check_side(True),
            ["limit_up", "risk_warning", "limit_up", "", "", "special_price_rule"],
        )
        self.assertEqual(
            check_side(False), ["", "", "", "", "limit_down", "special_price_rule"]
        )


if __name__ == "__main__":
    unittest.main()
