"""Signal-clock guards, overlap-aware pairing and split-level model checks."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from flow import OUT, REPORT
from flow.analysis import interval, pressure
from flow.catalog import CURRENT, USE
from flow.features import KINDS, future
from flow.learn import fit_fold, matrix
from flow.report import package
from flow.residual import DELTAS, FIELDS, MORE, build_basis, correct
from growth.design import load


def panel():
    rng = np.random.default_rng(34527)
    n = 8
    dates = np.repeat(np.arange(88), n)
    x = pd.DataFrame(rng.normal(size=(len(dates), len(FIELDS))), columns=FIELDS)
    x["t"] = dates * 5
    x["signal"] = [f"week{t:03d}" for t in dates]
    x["j"] = np.tile(np.arange(n), 88)
    x["code"] = x.j.astype(str)
    x["gain"] = rng.normal(size=len(dates))
    x["price"] = x.gain * 0.1 + rng.uniform(-0.1, 0.1, len(dates))
    x["breadth"] = np.repeat(rng.uniform(size=88), n)
    return x


class ModelChecks(unittest.TestCase):
    def test_next_open_horizon_and_unavailable_price(self):
        p = SimpleNamespace(
            days=list(range(25)),
            open_active=np.ones((25, 3), bool),
            adj_open=np.ones((25, 3)),
        )
        p.adj_open[1] = [2, 4, 8]
        p.adj_open[21] = [3, 8, 4]
        p.open_active[1, 2] = False
        p.open_active[22, 1] = False
        x = pd.DataFrame({"t": [0, 0, 0, 1, 4], "j": [0, 1, 2, 1, 1]})
        first = future(p, x)
        self.assertEqual(first.rank_end.tolist(), [21, 21, 21, 22, 25])
        np.testing.assert_allclose(first.gain, [0.5, 1, np.nan, np.nan, np.nan])
        np.testing.assert_allclose(first.rank_label, [0, 0.5, np.nan, np.nan, np.nan])
        p.adj_open[0] = [400, 800, 1700]
        pd.testing.assert_frame_equal(first, future(p, x))

    def test_no_label_input_or_training_in_future(self):
        x = {
            "technical": pd.DataFrame(
                np.ones((2, 158)), columns=[f"c{k}" for k in range(158)]
            )
        }
        x.update(
            {k: pd.DataFrame(np.ones((2, len(v))), columns=v) for k, v in KINDS.items()}
        )
        data, names = matrix(x, list(x))
        self.assertEqual(data.shape, (2, 181))
        self.assertFalse(
            {"gain", "rank_label", "execute", "financing", "buy_share", "profit_delta"}
            & set(names)
        )
        for invalid in ("gain", "t", "peer", "rank_label"):
            with self.assertRaises(ValueError):
                matrix(
                    {**x, "technical": x["technical"].rename(columns={"c1": invalid})},
                    list(x),
                )
        a = np.ones((10002, 1))
        y = a.ravel()
        idx = np.arange(10001)
        with self.assertRaises(ValueError):
            fit_fold(a, y, np.full(len(y), 51), 50, idx, np.array([10001]), {}, 1)
        with self.assertRaises(ValueError):
            fit_fold(a, y, np.full(len(y), 50), 50, idx, np.array([0]), {}, 1)

    def test_maturing_correction_and_postcut_corruption(self):
        z = panel()
        z.loc[z.t < 80, FIELDS[3]] = np.nan
        design = build_basis(z)
        self.assertTrue(np.isfinite(design).all())
        self.assertTrue((design[z.t < 80, 3] == 0).all())
        np.testing.assert_allclose(
            design[:, :17].reshape(88, 8, 17).mean(axis=1), 0, atol=1e-15
        )
        original, log = correct(z)
        active = [s for s in log if s["active"]]
        start = active[0]["cut"]
        self.assertTrue(
            all(
                v["target_end"] <= v["cut"] and v["training_weeks"] >= 52
                for v in active
            )
        )
        for arm in MORE:
            np.testing.assert_array_equal(
                original[original.t < start][arm], original[original.t < start].price
            )
        altered = z.copy()
        altered.loc[altered.t + 21 > start, "gain"] = (
            -117 * altered.loc[altered.t + 21 > start, "gain"]
        )
        altered.loc[altered.t > start, FIELDS] = 0
        result, _ = correct(altered)
        pd.testing.assert_frame_equal(
            result[result.t <= start], original[original.t <= start]
        )
        self.assertFalse(np.allclose(original.conditioned, result.conditioned))
        np.testing.assert_allclose(
            original.conditioned,
            original.price + original[DELTAS].sum(axis=1),
            atol=1e-12,
        )

    def test_week_pairing_and_missing_returns(self):
        allrows = []
        for i in range(30):
            for j, (code, y) in enumerate(
                ((1, 0.08), (0, 0.04), (-1, -0.02), (2, np.nan))
            ):
                allrows.append(
                    (
                        i,
                        str(2017 + i // 16),
                        code if i > 0 or j != 0 else 0,
                        y if i > 0 else 0.1,
                    )
                )
        z = pd.DataFrame(allrows, columns=["t", "execute", "label", "gain"])
        raw, weekly = pressure(z)
        self.assertEqual(raw["strong"]["n"], 29)
        self.assertAlmostEqual(raw["strong"]["pool"], (0.08 + 0.04 - 0.02) / 3)
        self.assertTrue(np.isnan(weekly.strong.iloc[0]))
        self.assertEqual(raw["strong"]["positive"], 29)
        self.assertEqual(interval([0.125] * 17)["range"], [0.125, 0.125])
        with self.assertRaises(ValueError):
            interval(np.full(13, np.nan))

    def test_escape_and_bad_numbers(self):
        import json

        data = {"note": "</script><script>1</script>", "title": "审阅行情"}
        packed = package(data)
        self.assertNotIn("</script", packed)
        self.assertEqual(json.loads(packed), data)
        with self.assertRaises(ValueError):
            package({"bad": np.nan})


@unittest.skipUnless((OUT / "exports.json").is_file(), "尚未生成六期展示")
class FrozenData(unittest.TestCase):
    def test_model_counts_and_clocks(self):
        logs = load(OUT / "fits.json")["models"]
        self.assertEqual(len(logs), 896)
        self.assertTrue(all(r["last_label"] <= r["from"] <= r["to"] for r in logs))
        self.assertEqual(
            {
                k: len([r for r in logs if r["arm"] == k])
                for k in {r["arm"] for r in logs}
            },
            dict.fromkeys(load(OUT / "plan.json")["plan"]["groups"], 128),
        )
        z = pd.read_csv(REPORT / "flow_inputs.csv")
        self.assertTrue(z[USE].between(1, 128).all())
        self.assertEqual(int(z[CURRENT].gt(0).sum()), 110)
        self.assertEqual(
            set(z.loc[z["类别"].eq("新增资金线索") & z[CURRENT].gt(0), "指标"]),
            {"turn_20", "volume_ratio", "agreement", "up5", "close20"},
        )

    def test_snapshot_account_and_factor_boundaries(self):
        data = load(REPORT / "flow.json")
        self.assertEqual(len(data["stocks"]), 298)
        self.assertTrue(
            all(
                r["fin_known"] < r["signal"]
                and r["value_date"] < r["signal"]
                and not r["execute"]
                and "gain" not in r
                for r in data["stocks"]
            )
        )
        self.assertEqual(len(data["followup"]), 24)
        self.assertEqual(
            len(
                [
                    r
                    for r in data["followup"]
                    if r["原八项"] == "是" and r["近期秩相关"] < 0
                ]
            ),
            8,
        )
        self.assertTrue(
            all(r["近期三种分块均未跨零"] == "否" for r in data["followup"])
        )
        for k in data["groups"]:
            for mode in data["cost"]:
                past = data["accounts"]["dev"][k][mode]
                recent = data["accounts"]["recent"][k][mode]
                self.assertEqual(len(past["windows"]), 73)
                self.assertEqual(
                    (recent["windows"], recent["n"], recent["hits"]), ([], 0, None)
                )
                for r in [past, recent]:
                    self.assertEqual(r["equity"][0], 100000000)
                    self.assertEqual(r["equity"][-1], r["end_fen"])
                    self.assertEqual(
                        r["net_fen"], r["price_fen"] + r["dividend_fen"] - r["cost_fen"]
                    )
                    self.assertLessEqual(r["drawdown"], r["open_dd"])
                    self.assertLessEqual(r["open_dd"], r["upper"])
        self.assertEqual(
            data["accounts"]["recent"]["combined"]["standard"]["end_fen"], 87902795
        )
        self.assertEqual(data["accounts"]["dev"]["combined"]["standard"]["hits"], 0)
