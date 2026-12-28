"""Precise price windows, exchange activity, maturity barriers and paper isolation."""

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from alpha import PLAN, daily, design, funding, panel, safeguard
from alpha.common import read, write


def bars():
    days = pd.bdate_range("2021-11-01", periods=94).strftime("%Y-%m-%d").tolist()
    codes = ["sh.600001", "sz.000002"]
    n = len(days)
    t = np.arange(n)[:, None]
    close = np.repeat(1020 + np.round(45 * np.sin(t / 3)), 2, axis=1)
    prev = np.roll(close, 1, axis=0)
    op = prev + np.where(t % 2, 3, -5)
    high = np.maximum(op, close) + 5
    low = np.minimum(op, close) - 11
    amount = np.repeat((t + 1) * 10_000.0, 2, axis=1)
    volume = 100 * amount / ((high + low) / 2)
    return SimpleNamespace(
        days=days,
        codes=np.array(codes),
        t={d: i for i, d in enumerate(days)},
        j=dict(zip(codes, range(2), strict=True)),
        o=op,
        h=high,
        low=low,
        c=close,
        prev=prev,
        amount=amount,
        volume=volume,
        active=np.ones_like(close, bool),
        open_active=np.ones_like(close, bool),
        st=np.zeros_like(close, bool),
        adj_open=op / 100,
    )


class ClockTests(unittest.TestCase):
    def test_daily_causal_and_arithmetic(self):
        p = bars()
        T = 50
        first = daily.daily(p, [T], [0])
        path = np.log(p.c[T - 19 : T + 1, 0] / p.prev[T - 19 : T + 1, 0])
        self.assertAlmostEqual(
            first.d_efficiency.iat[0], path.sum() / np.abs(path).sum()
        )
        self.assertAlmostEqual(first._mom20.iat[0], p.c[T, 0] / p.c[T - 20, 0] - 1)
        amt = p.amount[T - 19 : T + 1, 0]
        ex = 100 * amt / p.volume[T - 19 : T + 1, 0]
        self.assertAlmostEqual(
            first.d_vwap.iat[0],
            np.average(p.c[T - 19 : T + 1, 0] / ex - 1, weights=amt),
        )
        expected = [
            path[i + 1] for i in range(19) if amt[i] > amt.mean() and path[i] > 0
        ]
        self.assertAlmostEqual(first.d_follow.iat[0], np.mean(expected))
        # A future leak through high, volume, next-day return or amount must fail.
        for col in ("o", "h", "low", "c", "prev", "volume", "amount"):
            a = getattr(p, col)
            a[T + 1 :] = 99999
            a[: T - 19] = 88888
            a[:, 1] = 77777
        pd.testing.assert_frame_equal(first, daily.daily(p, [T], [0]), check_exact=True)
        p.active[T - 3 : T - 1, 0] = False
        self.assertTrue(daily.daily(p, [T], [0])[list(daily.DAILY)].isna().all().all())

    def test_flat_and_suspended_not_fabricated(self):
        p = bars()
        for field in ("o", "h", "low", "c", "prev"):
            getattr(p, field)[:] = 500
        p.amount[:] = 1000
        p.volume[:] = 200
        row = daily.daily(p, [26], [1]).iloc[0]
        for key in ("d_follow", "d_efficiency", "d_down_dry", "d_fade", "d_recovery"):
            self.assertTrue(np.isnan(row[key]))
        for key in ("d_persist", "d_impact", "d_draw_resist", "d_vwap"):
            self.assertEqual(row[key], 0)
        p.active[26, 1] = False
        self.assertTrue(daily.daily(p, [26], [1])[list(daily.DAILY)].isna().all().all())
        with self.assertRaisesRegex(ValueError, "越界"):
            daily.daily(p, [18], [0])

    def test_maturity_and_missing_opens(self):
        p = bars()
        t = np.array([20, 33, 44, 45, 54, 61, 93])
        j = np.zeros_like(t)
        p.open_active[t[4] + 1, 0] = False
        p.open_active[t[5] + 6, 0] = False
        raw = np.r_[p.adj_open[t[:-1] + 21, 0] / p.adj_open[t[:-1] + 1, 0] - 1, np.nan]
        raw[4] = np.nan
        df = pd.DataFrame(
            {
                "t": t,
                "j": j,
                "code": p.codes[j],
                "signal": np.array(p.days)[t],
                "execute": [p.days[i + 1] if i + 1 < len(p.days) else "" for i in t],
                "gain": raw,
            }
        )
        y = panel.labels(p, df, read(PLAN))
        self.assertEqual(
            y.epoch.tolist(),
            [
                "train",
                "train",
                "validation",
                "validation",
                "validation",
                "validation",
                "snapshot",
            ],
        )
        self.assertTrue(
            np.isnan(y.y20.iat[1]) and y.end20.iat[1] == "" and np.isfinite(y.y5.iat[1])
        )
        self.assertTrue(y.loc[4, ["y5", "y20"]].isna().all())
        self.assertTrue(
            y.end20.iat[4] != "" and np.isnan(y.y5.iat[5]) and np.isfinite(y.y20.iat[5])
        )
        self.assertTrue(y.loc[6, ["y5", "y20"]].isna().all())
        df.loc[0, "gain"] = 44.0
        with self.assertRaisesRegex(ValueError, "20日端点"):
            panel.labels(p, df, read(PLAN))
        df.loc[0, "execute"] = df.signal.iat[0]
        with self.assertRaisesRegex(ValueError, "时钟"):
            panel.labels(p, df, read(PLAN))

    def test_first_close_is_calendar_not_label(self):
        x = pd.Series(["2021-12-31", "2022-01-04", "2024-12-31", "2025-01-02", ""])
        self.assertEqual(
            panel.epoch(x, read(PLAN)).tolist(),
            ["train", "validation", "validation", "recent", "snapshot"],
        )
        with self.assertRaisesRegex(ValueError, "范围|区间"):
            panel.epoch(pd.Series(["2026-12-28"]), read(PLAN))


class FinancingTests(unittest.TestCase):
    def setUp(self):
        p = self.p = bars()
        self.t = 70
        self.x = pd.DataFrame(
            {
                "t": 70,
                "j": [0, 1],
                "signal": p.days[70],
                "code": p.codes,
                "sample": "live",
            }
        )
        self.raw = pd.DataFrame(
            [
                {
                    "code": c,
                    "date": day,
                    "buy": i * 10,
                    "balance": 20000 + 5 * i,
                    "repay": (i * 10 - 5 if c.startswith("sh.") else None),
                }
                for c in p.codes
                for i, day in enumerate(p.days)
            ]
        )

    def calculate(self):
        return funding.build(self.raw, self.p, self.x, compare=False)[0]

    def test_previous_day_and_full_window(self):
        result = self.calculate()
        a = self.p.amount[50:70, 0]
        b = np.arange(50, 70) * 10.0
        z = result.iloc[0]
        self.assertAlmostEqual(z.f_fraction, b.sum() / a.sum())
        self.assertAlmostEqual(
            z.f_change, b[-5:].sum() / a[-5:].sum() - b[:15].sum() / a[:15].sum()
        )
        self.assertAlmostEqual(
            z.f_steady, min(b.reshape(-1, 5).sum(1) / a.reshape(-1, 5).sum(1))
        )
        self.assertAlmostEqual(z.f_quiet, b[:10].sum() / a[:10].sum())
        self.assertAlmostEqual(z.f_balance, 100 / a.sum())
        self.assertEqual(z._credit_last, self.p.days[69])
        self.raw.loc[self.raw.date >= self.p.days[70], ["balance", "buy"]] = 9e10
        self.p.amount[70:] = 42.0
        self.p.c[70:] = 42.0
        pd.testing.assert_frame_equal(result, self.calculate(), check_exact=True)

    def test_alert_does_not_forge_net_flow(self):
        self.raw.loc[self.raw.date == self.p.days[50], "balance"] += 101
        z = self.calculate()
        self.assertTrue(z.f_fraction.notna().all())
        self.assertTrue(z._credit_alert.iat[0] and not z._credit_alert.iat[1])
        self.assertTrue(np.isnan(z.f_balance.iat[0]) and np.isnan(z.f_joint.iat[0]))
        self.assertTrue(np.isfinite(z.f_balance.iat[1]))
        self.raw = self.raw.loc[
            ~((self.raw.code == self.p.codes[1]) & (self.raw.date == self.p.days[55]))
        ]
        self.assertTrue(self.calculate()[list(funding.FUNDING)].iloc[1].isna().all())

    def test_duplicates_and_missing_dates(self):
        self.raw = pd.concat([self.raw, self.raw.iloc[[60]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "重复"):
            self.calculate()
        self.raw = self.raw.loc[self.raw.date != self.p.days[60]]
        with self.assertRaisesRegex(ValueError, "缺整日"):
            self.calculate()

    def test_amount_error_and_suspension(self):
        self.raw.loc[self.raw.date == self.p.days[51], "buy"] = 9e8
        z = self.calculate()
        self.assertTrue(z._credit_bad_buy.all())
        self.assertTrue(z[list(funding.FUNDING)].isna().all().all())


class GuardTests(unittest.TestCase):
    def test_sealed_write(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "alpha.json"
            write(p, {"sample": "train"}, sealed=True)
            write(p, {"sample": "train"}, sealed=True)
            with self.assertRaisesRegex(ValueError, "封存"):
                write(p, {"sample": "future"}, sealed=True)
            self.assertEqual(read(p)["sample"], "train")
            self.assertEqual(len(list(Path(folder).iterdir())), 1)

    def test_protocol_and_paper_identity(self):
        self.assertTrue(design.lock()["plan"]["research_only"])
        self.assertGreater(safeguard.verify_inputs(), 10)
        g = safeguard
        books = {
            arm: {
                "orders": [0] * n,
                "cash": 100_000_000,
                "fills": 0,
                "positions": {},
                "breached": False,
                "ready": True,
            }
            for arm, n in g.COUNTS.items()
        }
        state = {
            "policy": {"paper_only": True},
            "session": g.SESSION,
            "signal": g.SIGNAL,
            "key": g.KEY,
            "first_session": g.SESSION,
            "books": books,
            "paused": False,
            "holds": {},
            "start": 100_000_000,
            "samples": 0,
        }
        args = (
            (1, g.INITIAL),
            ("install", g.INITIAL),
            datetime.fromisoformat("2026-12-28T09:29:30+08:00"),
        )
        self.assertTrue(g.validate(state, *args)["before"])
        books["combined"]["cash"] -= 1
        with self.assertRaisesRegex(ValueError, "余额"):
            g.validate(state, *args)
        state["paused"] = True
        with self.assertRaisesRegex(ValueError, "暂停"):
            g.validate(state, *args)


if __name__ == "__main__":
    unittest.main()
