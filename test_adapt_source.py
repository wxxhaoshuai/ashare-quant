"""Calendar, arithmetic, leakage and archive checks for the regime inputs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from adapt import source
from alpha.common import read
from features import Panel, blocks
from growth.model import extras
from regime.state import observe


def market_fixture():
    """One announced constituent change after the signal, with stock ties."""
    n, size, t = 130, 301, 122
    days = pd.bdate_range("2021-01-04", periods=n).strftime("%Y-%m-%d").tolist()
    codes = [f"sh.{600000 + i}" for i in range(size)]
    tech = {code: "B01行业" for code in codes}
    # The outgoing name rises. Its incoming replacement falls.
    close = 2000 + np.arange(n)[:, None] * np.where(np.arange(size) < 180, 1, -1)
    close[:, 2:10] += np.rint(
        7 * np.sin(np.arange(n)[:, None] / np.arange(2, 10))
    ).astype(int)
    previous = np.roll(close, 1, axis=0)
    previous[81, 7] -= 9
    previous[111, 8] -= 15
    bars = pd.DataFrame(
        {
            "code": np.tile(codes, n),
            "date": np.repeat(days, size),
            "open": close.ravel(),
            "high": close.ravel() + 2,
            "low": close.ravel() - 2,
            "close": close.ravel(),
            "preclose": previous.ravel(),
            "amount": 1e8,
            "volume": 1e6,
            "tradestatus": True,
            "isST": False,
        }
    )
    panel = Panel(bars, days)

    def members(effective, known):
        if known != days[t]:
            raise ValueError("membership after cutoff")
        return codes[:300] if effective == days[t] else codes[1:]

    m = SimpleNamespace(
        panel=panel,
        days=days,
        universe=SimpleNamespace(members=members),
        cfg={"min_history": 120, "min_daily_amount_20": 1, "min_active_60": 60},
        industry=lambda day: tech,
        index=pd.DataFrame({"000300": np.arange(n) + 1000}, index=days),
    )
    # Construct rows directly from the production observer, never from the verifier.
    state = observe(m, days[t], read(source.RULES))
    z = pd.DataFrame(
        {
            "t": t,
            "j": np.arange(1, 301),
            "code": codes[1:],
            "signal": days[t],
            "execute": days[t + 1],
            "industry": "B01行业",
            "sample": "dev",
            "price": 0.12,
            "combined": 0.22,
            "state": state["state"],
            **{k: state[k] for k in source.METRICS},
        }
    )
    return m, t, z


class PointInTime(unittest.TestCase):
    def test_matches_original_formula_under_splits_and_ties(self):
        m, t, z = market_fixture()
        p = m.panel
        x = blocks(p, z.t.to_numpy(), z.j.to_numpy())
        panels = {
            name: np.ones(p.c.shape)
            for name in ("turn", "peTTM", "pbMRQ", "pcfNcfTTM", "psTTM")
        }
        legacy = extras(p, x, panels, 20)
        rebuilt = source._rebuild(m, z, [t])
        np.testing.assert_array_equal(
            rebuilt[["defensive", "leader"]], legacy[["base", "leader"]]
        )
        self.assertEqual(rebuilt.loc[10, "defensive"], rebuilt.loc[11, "defensive"])
        self.assertEqual(rebuilt.loc[10, "leader"], rebuilt.loc[11, "leader"])
        self.assertEqual(rebuilt.columns.tolist(), source.COLUMNS)

    def test_no_future_and_separate_execution_pool(self):
        m, t, z = market_fixture()
        original = source._rebuild(m, z, [t])
        self.assertEqual(original.breadth.iloc[0], 180 / 300)
        self.assertEqual(original.state.iloc[0], "rise")
        self.assertEqual(original.j.max(), 300)
        m.index.iloc[t + 1 :, :] = np.nan
        for arr in (m.panel.c, m.panel.factor, m.panel.adv, m.panel.active):
            arr[t + 1 :] = 0
        pd.testing.assert_frame_equal(
            original, source._rebuild(m, z, [t]), check_exact=True
        )
        # The day before this 121-session feature window is irrelevant.
        m.panel.c[: t - 120] = 0
        pd.testing.assert_frame_equal(
            original, source._rebuild(m, z, [t]), check_exact=True
        )

    def test_no_silent_repair(self):
        m, t, z = market_fixture()
        for broken in (
            z.assign(gain=0),
            z.assign(execute=z.signal),
            z.iloc[1:],
            z.assign(state="fall"),
            z.assign(breadth=179 / 300),
            z.assign(industry=""),
            z.assign(combined=np.inf),
            z.iloc[::-1],
        ):
            with self.assertRaises(ValueError):
                source._rebuild(m, broken, [t])
        with self.assertRaises(ValueError):
            source._styles(m.panel, 119, z.j.to_numpy())
        m.panel.factor[t, 2] = np.nan
        with self.assertRaises(ValueError):
            source._rebuild(m, z, [t])

    def test_drawdown_boundary_and_independent_check(self):
        m, t, z = market_fixture()
        m.index.iloc[t - 1] = 1300
        m.index.iloc[t] = 1170
        self.assertEqual(source._independent(m, t)["state"], "stress")
        with self.assertRaises(ValueError):
            source._rebuild(m, z, [t])

    def test_reject_stale_and_mismatched_sources(self):
        with (
            patch.object(
                source, "read", return_value={"key": source.SIGNAL_KEY, "plan": {}}
            ),
            self.assertRaises(ValueError),
        ):
            source._plan()
        with (
            patch.object(source, "sha", return_value="f" * 64),
            self.assertRaises(ValueError),
        ):
            source._reference()


@unittest.skipUnless(source.FLOW.exists() and source.SIGNAL.exists(), "需要本机归档")
class ArchivedPanels(unittest.TestCase):
    def test_full_rebuild_and_isolation(self):
        before = source.inputs()
        with patch.object(
            source.daily, "read", side_effect=AssertionError("snapshot in history")
        ):
            history = source.history()
        with patch.object(
            source.archive,
            "check_scores",
            side_effect=AssertionError("history in snapshot"),
        ):
            live = source.snapshot()
        self.assertEqual(source.inputs(), before)
        self.assertEqual(history.columns.tolist(), source.COLUMNS)
        self.assertEqual(live.columns.tolist(), source.COLUMNS)
        self.assertTrue(
            set(source.COLUMNS).isdisjoint(
                {"gain", "rank_end", "label", "y", "rank_label"}
            )
        )
        self.assertTrue(history.signal.lt(history.execute).all())
        self.assertEqual(
            history.groupby("sample").signal.nunique().to_dict(),
            {"dev": 408, "recent": 100},
        )
        self.assertEqual(len(history), 146239)
        self.assertEqual(history.execute.max(), "2026-12-07")
        self.assertEqual(live.code.nunique(), 300)
        self.assertTrue(live.execute.eq("").all())
        self.assertTrue(live.signal.eq("2026-12-25").all())
        self.assertTrue(live["sample"].eq("snapshot").all())
        self.assertTrue(live.state.eq("stress").all())


if __name__ == "__main__":
    unittest.main()
