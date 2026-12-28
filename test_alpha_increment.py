"""Single-factor marginal portfolio diagnostics, entirely on deterministic fixtures."""

import unittest

import numpy as np
import pandas as pd

from alpha import PLAN, blend, usage
from alpha import contribution as c
from alpha.common import read


class IncrementTests(unittest.TestCase):
    def test_grouped_and_individual_missing_scores_recomputed(self):
        cfg = read(PLAN)["mix"]
        x = pd.DataFrame(
            {
                "code": [str(i) for i in range(101)],
                "t": 10,
                "j": np.arange(101),
                "sample": "dev",
                "epoch": "validation",
                "state": "rise",
                "signal": "2024-06-14",
                "execute": "2024-06-17",
                "industry": "A",
                "price": np.arange(101) % 11,
            }
        )
        cat = {}
        rng = np.random.default_rng(87)
        for family in cfg["families"].values():
            for j in range(4):
                k = family + str(j)
                cat[k] = {"name": k, "family": family, "direction": 2 * (j % 2) - 1}
                x[k] = rng.normal(size=len(x))
                if family == "minute":
                    x.loc[:20, k] = np.nan
                elif family == "daily":
                    x.loc[j:19, k] = np.nan
        group, details = blend.scores(x, cat, cfg)
        singles, _, logs = c.portfolios(x, cat, cfg)

        def verify():
            return usage.audit(x, cat, cfg, group, details, singles, logs)

        frame, meta = verify()
        self.assertEqual(meta["changed_when_inactive"], 0)
        self.assertEqual(meta["inactive_weeks"], 1)
        self.assertEqual(frame.loc[frame.arm == "micro_mix", "fallback"].iat[0], 101)
        logs.loc[0, "used"] += 1
        with self.assertRaises(AssertionError):
            verify()
        logs.loc[0, "used"] -= 1
        group.loc[0, "micro_mix"] += 1e-10
        with self.assertRaises(AssertionError):
            verify()

    def test_exact_tie_at_twentieth_holding(self):
        from backtest import select

        cfg = read(PLAN)["mix"]
        ix = np.arange(1, 301)
        ranks = ix.copy()
        ranks[[279, 275, 280, 271]] = ix[[275, 279, 271, 280]]
        x = pd.DataFrame(
            {
                "t": 100,
                "j": ix - 1,
                "code": [f"{i:06}" for i in ix],
                "signal": "2024-01-05",
                "execute": "2024-01-08",
                "sample": "dev",
                "epoch": "validation",
                "state": "rise",
                "industry": (ix % 10).astype(str),
                "price": ix.astype(float),
            }
        )
        cat = {
            k: {"family": k, "direction": 1, "name": k}
            for k in cfg["families"].values()
        }
        for k in cat:
            x[k] = ranks
        z, arms, _ = c.portfolios(x, cat, cfg)
        groups, _ = blend.scores(x, cat, cfg)
        for data, keys in ((z, arms), (groups, blend.ARMS)):
            for field in set(keys) - {"price"}:
                self.assertEqual(data[field].iat[279], 0.929)
                self.assertEqual(data[field].iat[280], 0.929)
                chosen = select(
                    data, field, {}, {"positions": 20, "max_names_per_industry": 5}
                )
                self.assertEqual(chosen[-1], "000280")
                self.assertNotIn("000281", chosen)

    def test_exact_missing_and_tied_midranks(self):
        from fractions import Fraction

        rng = np.random.default_rng(9025)
        x = rng.integers(0, 35, (300, 18)).astype(float)
        x[rng.random(x.shape) < 0.06] = np.nan
        x[:, 0] = np.nan
        frame = pd.DataFrame(x)
        raw = frame.rank()
        cfg = read(PLAN)["mix"]
        base = [Fraction(int(2 * i + 1), 600) for i in range(300)]
        mixed, used, _ = blend.one_group(x, base, cfg)
        for i in np.flatnonzero(used):
            eligible = [
                Fraction(int(2 * v - 1), 2 * int(frame[k].count()))
                for k, v in raw.iloc[i].items()
                if np.isfinite(v)
            ]
            self.assertEqual(mixed[i], sum(eligible) / len(eligible))
        np.testing.assert_array_equal(
            blend.midranks(x), ((raw - 0.5) / frame.count()).to_numpy()
        )
        with self.assertRaisesRegex(ValueError, "重合"):
            blend.as_floats([Fraction(1, 2), Fraction(1, 2) + Fraction(1, 10**20)])

    def test_partial_coverage_does_not_change_budget(self):
        n = 20
        x = pd.DataFrame(
            {
                "t": 100,
                "j": np.arange(n),
                "code": np.arange(n).astype(str),
                "signal": "2024-01-05",
                "execute": "2024-01-08",
                "sample": "dev",
                "epoch": "validation",
                "state": "rise",
                "industry": "同业",
                "price": np.arange(n, dtype=float),
            }
        )
        x["a"] = x.price
        x["b"] = -x.price
        x["c"] = 2.0
        x.loc[:3, "a"] = np.nan
        x.loc[:4, "b"] = np.nan
        cat = {
            "a": {"family": "daily", "direction": -1, "name": "A"},
            "b": {"family": "minute", "direction": 1, "name": "B"},
            "c": {"family": "base", "direction": 1, "name": "C"},
        }
        z, arms, counts = c.portfolios(x, cat, read(PLAN)["mix"])
        self.assertEqual(set(arms), {"price", "extra01", "extra02"})
        base = blend.midranks(x.price.to_numpy())
        np.testing.assert_allclose(z.extra02, base)
        np.testing.assert_allclose(z.extra01[:4], base[:4])
        np.testing.assert_allclose(
            z.extra01[4:],
            0.8 * base[4:] + 0.2 * blend.midranks(-x.price.to_numpy()[4:]),
        )
        self.assertEqual(counts.used.to_list(), [16, 0])
        with self.assertRaisesRegex(ValueError, "结果"):
            c.portfolios(x.assign(observed20=1), cat, read(PLAN)["mix"])

    def test_weekly_open_anchor_and_holiday(self):
        nav = {
            "dates": [
                "2024-12-31",
                "2025-01-02",
                "2025-01-03",
                "2025-01-06",
                "2025-01-07",
            ],
            "arms": {
                "price": {
                    k: [100000000, 100000000, 98000000, 99000000, 100000000]
                    for k in c.MODES
                },
                "q": {
                    k: [100000000, 110000000, 105000000, 98000000, 97000000]
                    for k in c.MODES
                },
            },
        }
        dates, moves = c.weekly_logs(nav, {"a": "q"})
        self.assertEqual(dates, ["2025-01-03", "2025-01-07"])
        self.assertAlmostEqual(moves["a", "standard"].sum(), np.log(0.97))
        self.assertAlmostEqual(moves["a", "standard"][0], np.log(1.05 / 0.98))
        nav["arms"]["q"]["double"][0] = 102
        with self.assertRaisesRegex(ValueError, "净值"):
            c.weekly_logs(nav, {"a": "q"})

    def test_attribution_in_fen(self):
        base = {
            "arm": "price",
            "sample": "validation",
            "scenario": "double",
            "net_fen": 50,
            "cost_fen": 10,
            "pnl": {"price_fen": 59, "dividend_fen": 1},
        }
        add = {
            **base,
            "arm": "extra01",
            "net_fen": -12,
            "cost_fen": 14,
            "pnl": {"price_fen": -4, "dividend_fen": 6},
        }
        self.assertEqual(
            c.difference(add, base),
            {"price_fen": -63, "dividend_fen": 5, "cost_fen": 4, "net_fen": -62},
        )
        with self.assertRaisesRegex(ValueError, "费用不符"):
            c.difference(dict(add, scenario="standard"), base)
        with self.assertRaisesRegex(ValueError, "净损益"):
            c.difference(dict(add, net_fen=-11), base)

    def test_joint_gate_and_zero_difference(self):
        n = 84
        rng = np.random.default_rng(8431)
        dates = (
            pd.date_range("2020-01-03", periods=n + 1, freq="W-FRI")
            .strftime("%Y-%m-%d")
            .tolist()
        )
        cfg = dict(read(PLAN)["evaluation"], replications=500)
        accounts = []
        nav = {}
        stats = []
        for e in blend.SAMPLES:
            start = 100000000
            curve = np.rint(
                start * np.exp(np.r_[0.0, rng.normal(0.003, 0.0003, n).cumsum()])
            ).astype(int)
            arms = {}
            for k in ["price", "one", "two"]:
                path = curve.tolist() if k == "one" else [start] * (n + 1)
                arms[k] = {mode: path for mode in c.MODES}
                for mode in [*c.MODES, "prefunded"]:
                    total = path[-1] / start - 1
                    accounts.append(
                        {
                            "arm": k,
                            "sample": e,
                            "scenario": mode,
                            "net_fen": path[-1] - start,
                            "pnl": {"price_fen": path[-1] - start, "dividend_fen": 0},
                            "end_fen": path[-1],
                            "cost_fen": 0,
                            "total": total,
                            "cagr": total,
                            "bench": 0,
                            "vs_bench": total,
                            "vs_price": total,
                            "open_dd": 0,
                            "upper": 0,
                            "upper_within": True,
                            "open_within": True,
                            "n": 0,
                            "hits": 0,
                            "fills": 0,
                            "orders": 0,
                        }
                    )
            nav[e] = {"dates": dates, "arms": arms}
            for key in ("a", "b"):
                stats.extend(
                    {
                        "signal": ds,
                        "epoch": e,
                        "factor": key,
                        "active": True,
                        "rows": 300,
                        "used": 300,
                    }
                    for ds in dates[1:]
                )
        ledger = {"nav": nav, "accounts": accounts, "audit": {}}
        info = {
            "method": cfg,
            "arms": {"a": "one", "b": "two"},
            "seeds": [9, 12],
            "locked": "test-only",
        }
        primary = {"checks": {"a": {"pass": True}, "b": {"pass": True}}}
        summary, paths = c.summarize(ledger, pd.DataFrame(stats), info, primary, 0.8)
        self.assertEqual(len(paths), n * 2 * 2 * 2)
        self.assertEqual(summary["passed"], ["a"])
        self.assertFalse(summary["checks"]["b"]["lower_gate"])
        self.assertTrue(summary["checks"]["a"]["net_gate"])
        primary["checks"]["a"]["pass"] = False
        self.assertEqual(
            c.summarize(ledger, pd.DataFrame(stats), info, primary, 0.8)[0]["passed"],
            [],
        )
        accounts[4]["total"] += 0.02
        with self.assertRaisesRegex(ValueError, "复原"):
            c.summarize(ledger, pd.DataFrame(stats), info, primary, 0.8)


if __name__ == "__main__":
    unittest.main()
