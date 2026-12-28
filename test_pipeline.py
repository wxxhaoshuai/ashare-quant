"""Integration checks for the research pipeline and historical data when present."""

import json
import tempfile
import unittest
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from assemble import checked_bars, read_files
from backtest import audit_files, simulate
from evaluation import choose
from features import CONFIG, Panel, blocks, forward_label, weekly_indices
from ingest import DATA, RAW
from metrics import account_metrics, annual_stats, block_interval, gate
from signals import score_frame
from universe import Universe, calendar


class Statistics(unittest.TestCase):
    def test_drawdown_includes_initial_cash(self):
        a = annual_stats([-0.2, 0.25], [0.0, 0.0], ["2021-01-04", "2021-01-05"], "2020-12-31")
        self.assertAlmostEqual(a["total"], 0)
        self.assertAlmostEqual(a["drawdown"], 0.2)
        self.assertEqual(a["peak"], "2020-12-31")
        self.assertEqual(a["recovery"], "2021-01-05")

    def test_paired_interval_identical(self):
        x = np.arange(100) * 0.0001
        self.assertEqual(block_interval(x, x, pd.bdate_range("2021-01-01", periods=100)), [0.0, 0.0])

    def test_stress_is_binding(self):
        cfg = json.loads(CONFIG.read_bytes())
        item = {
            "total": 0.01,
            "total_excess": 0.03,
            "annual_excess": 0.02,
            "drawdown": 0.2,
            "full_targets": 1.0,
        }
        a = {s: {"period": dict(item)} for s in ("standard", "double", "prefunded")}
        self.assertFalse(gate(a, cfg, ["period"]))
        a["double"]["period"]["total"] = -0.01
        self.assertEqual(gate(a, cfg, ["period"]), ["period:double"])
        self.assertIsNone(choose({"alpha": a}, cfg, ["period"])[1])
        a["double"]["period"]["total"] = 0.01
        a["prefunded"]["period"]["total"] = 0
        self.assertEqual(gate(a, cfg, ["period"]), ["period:prefunded"])


@unittest.skipUnless(
    (DATA / "universe.json").exists() and (DATA / "benchmarks.parquet").exists(),
    "real data cache required",
)
class JanuaryRun(unittest.TestCase):
    def test_micro_replay(self):
        u = Universe()
        dates = [d for d in calendar() if "2020-05-01" <= d <= "2021-02-09"]
        cfg = json.loads(CONFIG.read_bytes())
        names = set(u.members("2021-01-04", "2020-12-31"))
        paths = [
            RAW / "bars" / f"{c}_{a}_{b}.parquet"
            for c, a, b in json.loads((DATA / "dev_bars.json").read_bytes())
            if c in names
        ]
        if len(paths) != 300 or not all(p.is_file() for p in paths):
            self.skipTest("January member prices not loaded")
        df = read_files(paths)
        df = checked_bars(df.loc[df.date.between(dates[0], dates[-1])].copy())
        self.assertFalse(
            df.loc[df.date.between("2021-01-04", "2021-01-15"), "preclose"]
            .ne(df.groupby("code").close.shift().loc[df.date.between("2021-01-04", "2021-01-15")])
            .any()
        )
        panel = Panel(df, dates)
        sec = pd.read_parquet(RAW / "sectors" / "2020-09-30.parquet")
        mapping = dict(zip(sec.code, sec.industry, strict=True))
        idx = pd.read_parquet(DATA / "benchmarks.parquet")
        m = SimpleNamespace(
            universe=u,
            panel=panel,
            cfg=cfg,
            days=dates,
            industry=lambda d: mapping,
            actions=defaultdict(list),
            manifest={"snapshot": "integration-test"},
        )
        scores = []
        for t in weekly_indices(dates):
            if "2020-12-31" <= dates[t] < "2021-01-15":
                ids = panel.eligible(t, names, cfg)
                x = blocks(panel, np.full(len(ids), t), ids)
                # No model or reported performance in this accounting-only check.
                z = score_frame(m, x, np.arange(len(x)), x.momentum.to_numpy())
                scores.append(z)
                for j in ids[:10]:
                    raw = df[df.code == panel.codes[j]].set_index("date")
                    path = raw.loc[dates[t - 60] : dates[t]]
                    gain = (path.close.iloc[1:] / path.preclose.iloc[1:]).prod()
                    loc = x.loc[x.j == j].iloc[0]
                    self.assertAlmostEqual(loc.ROC60, 1 / gain, 6)
                    self.assertAlmostEqual(loc.momentum, gain - 1, 8)
                    self.assertAlmostEqual(
                        loc.KMID, raw.at[dates[t], "close"] / raw.at[dates[t], "open"] - 1, 6
                    )
                    obs = raw.loc[dates[t + 1] : dates[t + 6]]
                    label = (obs.open.iloc[-1] / obs.open.iloc[0]) * (
                        obs.close.iloc[:-1].to_numpy() / obs.preclose.iloc[1:].to_numpy()
                    ).prod() - 1
                    target = forward_label(panel.adj_open, panel.active, np.array([t]), np.array([j]))[
                        0
                    ]
                    if np.isfinite(target):
                        self.assertAlmostEqual(label, target, 8)
        combined = pd.concat(scores)
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("equal", "momentum"):
                path = simulate(
                    m, combined, kind, "standard", folder, start="2021-01-01", end="2021-01-15"
                )
                stats = audit_files(m, path)
                self.assertEqual(stats["days"], 10)
                self.assertGreater(stats["orders"], 10)
                blank = pd.DataFrame(columns=["date", "mature", "momentum"])
                perf = account_metrics(path, cfg, idx, {"sample": ("2021-01-01", "2021-01-15")}, blank)
                self.assertEqual(perf["sample"]["weeks"], 2)
                self.assertEqual(perf["sample"]["end_equity"], stats["final_equity_fen"] / 100)


if __name__ == "__main__":
    unittest.main()
