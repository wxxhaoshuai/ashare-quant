"""Read-only live data provenance checks. No paper account or market service needed."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha import PLAN, ROOT, panel
from alpha import live_panel as live
from alpha.common import digest, read, sha
from features import Panel
from flow import margin
from flow.credit import measure


@unittest.skipUnless(live.SIGNAL.is_file(), "需要封存的12月25日信号")
class LivePanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def forbidden(*args, **kwargs):
            raise AssertionError("只读接口调用了写入、网络或交易")

        with (
            patch.object(margin, "download", forbidden),
            patch.object(margin, "write_json", forbidden),
            patch.object(live.daily, "build", forbidden),
            patch("sqlite3.connect", forbidden),
            patch("subprocess.run", forbidden),
            patch("pathlib.Path.write_bytes", forbidden),
            patch("pathlib.Path.write_text", forbidden),
        ):
            cls.p, cls.rows, cls.values, cls.meta = live.read()
        cls.plan = read(live.SIGNAL)["plan"]
        cls.original = (
            pd.DataFrame(list(cls.plan["stocks"].values()))
            .sort_values("code")
            .reset_index(drop=True)
        )

    def test_clock_and_evidence(self):
        p, rows, meta = self.p, self.rows, self.meta
        self.assertIsInstance(p, Panel)
        self.assertEqual(p.days[-1], "2026-12-25")
        self.assertNotIn("2026-12-28", p.t)
        self.assertGreaterEqual(len(p.days), 121)
        self.assertEqual(list(rows), panel.META + read(PLAN)["base"])
        self.assertEqual(len(rows), rows.code.nunique())
        self.assertEqual(len(rows), 300)
        self.assertTrue(rows["sample"].eq("live").all())
        self.assertTrue(rows.signal.eq("2026-12-25").all())
        self.assertTrue(rows.execute.eq("2026-12-28").all())
        self.assertTrue(rows.state.eq("stress").all())
        self.assertEqual(meta["state"], "stress")
        np.testing.assert_array_equal(p.codes[rows.j.to_numpy()], rows.code)
        np.testing.assert_array_equal(
            np.asarray(p.days)[rows.t.to_numpy()], rows.signal
        )
        np.testing.assert_array_equal(p.c[rows.t, rows.j], self.original.close)
        np.testing.assert_array_equal(rows.price, self.original.price)
        self.assertEqual(meta["key"], digest(self.plan))
        for name, expected in meta["sources"].items():
            self.assertEqual(sha(ROOT / name), expected)
        self.assertEqual(json.loads(json.dumps(meta, allow_nan=False)), meta)

    def test_original_targets_are_not_fills(self):
        # Captured independently from the 12/25 stock export, in original price rank.
        expected = "1a2f2a137f848313917011d506b241352e13e3eee2645c5e28ca521f54562df2"
        selected = self.meta["price_selected"]
        self.assertEqual(digest(selected), expected)
        self.assertEqual(len(set(selected)), 20)
        self.assertIn("sh.600519", selected)
        self.assertLessEqual(
            self.rows.set_index("code").loc[selected].industry.value_counts().max(), 4
        )

    def test_independent_base_factors(self):
        raw = pd.read_parquet(live.MANIFEST.parent / "bars.parquet")
        traded = raw[raw.code.isin(self.rows.code) & raw.tradestatus]
        turns = traded.pivot(index="date", columns="code", values="turn").reindex(
            self.p.days[-60:]
        )
        grouped = self.rows.set_index("code").sort_index()
        np.testing.assert_allclose(grouped.turn_20, turns.tail(20).mean(), rtol=1e-12)
        np.testing.assert_allclose(
            grouped.turn_ratio, turns.tail(5).mean() / turns.mean(), rtol=1e-12
        )
        for j in (0, 99, 156, 220, 299):
            p = self.p
            row = grouped.loc[p.codes[j]]
            x = traded.loc[traded.code == p.codes[j]].sort_values("date").tail(20)
            self.assertEqual(len(x), 20)
            direction = np.sign(x.close - x.preclose)
            clv = ((2 * x.close - x.high - x.low) / (x.high - x.low)).fillna(0)
            self.assertAlmostEqual(row.close20, np.average(clv, weights=x.amount))
            self.assertAlmostEqual(row.up20, np.average(direction, weights=x.amount))
            self.assertAlmostEqual(
                row.agreement, direction.where(np.sign(clv) == direction, 0).mean()
            )
            self.assertAlmostEqual(
                row.volume_ratio, x.amount.iloc[-5:].mean() / x.amount.iloc[:-5].mean()
            )
            c = p.c[-31:, j] * p.factor[-31:, j]
            v = p.volume[-31:, j] / p.factor[-31:, j]
            self.assertAlmostEqual(
                row.CORR20, np.corrcoef(c[-20:], np.log1p(v[-20:]))[0, 1], places=6
            )
            self.assertAlmostEqual(
                row.CORD30,
                np.corrcoef(c[1:] / c[:-1], np.log1p(v[1:] / v[:-1]))[0, 1],
                places=6,
            )

    def test_credit_ends_before_signal_and_preserves_missing_values(self):
        values = self.values
        self.assertEqual(list(values), ["date", "code", "buy", "balance", "repay"])
        self.assertEqual(values.date.unique().tolist(), self.p.days[-22:-1])
        self.assertEqual(values.date.max(), "2026-12-24")
        self.assertEqual(len(values), 74332)
        self.assertTrue(
            values.loc[values.code.str.startswith("sz."), "repay"].isna().all()
        )
        result, summary, _ = measure(
            self.p, live.DAY, self.rows.code.tolist(), values, self.meta
        )
        self.assertEqual((summary["matched"], summary["affected"]), (299, 183))
        self.assertEqual(
            result.loc[result.buy_share.isna(), "code"].tolist(), ["sh.603256"]
        )
        self.assertTrue(result.loc[result.balance_alert, "balance_delta"].isna().all())
        np.testing.assert_array_equal(result.buy_share, self.original.buy_share)

    def test_resealed_signal_tampering_rejected(self):
        plan = dict(self.plan, session="2026-12-29")
        amended = {"key": digest(plan), "plan": plan}
        with (
            patch.object(
                live,
                "load",
                side_effect=lambda path: amended if path == live.SIGNAL else read(path),
            ),
            self.assertRaisesRegex(ValueError, "模拟信号"),
        ):
            live._signal()

    def test_missing_or_altered_credit_stops_before_parsing(self):
        credit = self.meta["credit"]
        with (
            patch.object(
                margin, "resources", side_effect=AssertionError("凭证校验前不访问原件")
            ),
            patch.object(
                margin, "write_json", side_effect=AssertionError("不得补写凭证")
            ),
        ):
            wrong = [dict(credit, sha256="bad"), dict(credit, last="2026-12-25")]
            for record in wrong:
                with self.assertRaisesRegex(ValueError, "融资凭证"):
                    live._credit(self.p, self.original, record)
            with (
                patch.object(live, "RECEIPT", ROOT / "tmp/alpha/live/nonexistent.json"),
                self.assertRaisesRegex(ValueError, "融资凭证"),
            ):
                live._credit(self.p, self.original, credit)

    def test_future_exchange_rows_rejected(self):
        late = self.values.copy()
        late.loc[late.index[-1], "date"] = live.DAY
        with (
            patch.object(margin, "resources", return_value={}),
            patch.object(margin, "normalized", return_value=(late, {})),
            patch.object(margin, "metadata", return_value=read(live.RECEIPT)),
            self.assertRaisesRegex(ValueError, "交易所原件"),
        ):
            live._credit(self.p, self.original, self.meta["credit"])
