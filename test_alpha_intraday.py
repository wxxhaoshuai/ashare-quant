"""Local fixture tests for signal-day descriptors and tamper checks. No network calls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from alpha import intraday as lib
from alpha import minute_factors as mf
from alpha import minute_source as source

DAY = "2026-12-11"
PREVIOUS = "2026-12-04"
CODE = "sh.600000"


def bars(day=DAY):
    # Artificial test values never enter the on-disk research archive.
    return pd.DataFrame(
        {
            "date": day,
            "time": [day.replace("-", "") + x for x in mf.ENDS],
            "code": CODE,
            "open": "10.00",
            "high": "10.00",
            "low": "10.00",
            "close": "10.00",
            "volume": "20000",
            "amount": "200000",
            "adjustflag": "3",
        }
    )


def reference():
    return [1000, 1000, 1000, 1000, 960000, 9600000]


def extract(frame, ref=None):
    return mf.extract(
        frame, CODE, [DAY], {DAY: reference() if ref is None else ref}
    ).iloc[0]


class TestBarValidation(unittest.TestCase):
    def rejection(self, data, reason, ref=None):
        row = extract(data, ref)
        self.assertEqual(row.reason, reason)
        self.assertTrue(row[list(mf.FACTORS)].isna().all())
        self.assertFalse(row["strict"])

    def test_clock(self):
        self.assertEqual(
            [mf.ENDS[i] for i in (0, 23, 24, 47)],
            ["093500000", "113000000", "130500000", "150000000"],
        )
        self.rejection(bars().iloc[1:], "count")
        self.rejection(pd.concat([bars(), bars().tail(1)]), "count")
        self.rejection(bars(PREVIOUS), "missing")
        for bad in [
            "20261211094000000",
            "20261204100500000",
            "20261211120500000",
            "20261211150500000",
            None,
        ]:
            frame = bars()
            frame.loc[6, "time"] = bad
            self.rejection(frame, "clock")

    def test_code_adjustment_and_day(self):
        for field, value in [("code", "sz.000001"), ("adjustflag", "2")]:
            frame = bars()
            frame.loc[13, field] = value
            with self.assertRaises(ValueError):
                extract(frame)
        with self.assertRaises(ValueError):
            extract(pd.concat([bars(), bars(PREVIOUS)]))
        with self.assertRaises(ValueError):
            mf.extract(bars(), CODE, [DAY, DAY], {DAY: reference()})

    def test_daily_controls(self):
        for col, value, reason in [
            (3, 1001, "daily_close"),
            (1, 1011, "daily_range"),
            (2, 989, "daily_range"),
            (4, 9600, "daily_volume"),
            (5, 96000, "daily_amount"),
        ]:
            ref = reference()
            ref[col] = value
            self.rejection(bars(), reason, ref)
        frame = bars()
        frame.loc[12, "high"] = "10.01"
        self.rejection(frame, "daily_range")
        ref = reference()
        ref[1], ref[2] = 1004, 999
        row = extract(bars(), ref)
        self.assertEqual(row.reason, "ok")
        self.assertEqual(row.high_gap_fen, 4)
        self.assertEqual(row.low_gap_fen, 1)
        self.assertFalse(row["strict"])

    def test_per_bar_controls(self):
        for field, value, reason in [
            ("amount", "nan", "nonfinite"),
            ("volume", "bad", "nonfinite"),
            ("open", "inf", "nonfinite"),
            ("close", "0", "price"),
            ("open", "10.001", "price"),
            ("high", "9.99", "range"),
            ("volume", "19800.5", "volume_amount"),
            ("volume", "0", "volume_amount"),
            ("amount", "204000", "bar_notional"),
        ]:
            frame = bars()
            frame.loc[3, field] = value
            self.rejection(frame, reason)
        for indices in [[0, 1, 2, 3], [42, 43, 44, 45], list(range(9, 34))]:
            frame = bars()
            frame.loc[indices, ["volume", "amount"]] = "0"
            self.rejection(frame, "too_few_trades")


class TestDescriptors(unittest.TestCase):
    def test_flat_prices(self):
        row = extract(bars())
        self.assertTrue(row["strict"])
        self.assertEqual(row.reason, "ok")
        self.assertEqual(row.m_flow, 0)
        self.assertEqual(row.m_consistency, 0)
        self.assertTrue(np.isnan(row.m_vol_corr))
        self.assertTrue(np.isnan(row.m_downside))
        self.assertAlmostEqual(row.m_concentration, 1 / 48)
        self.assertTrue(
            all(
                k.startswith("m_") and v["direction"] in [-1, 1]
                for k, v in mf.FACTORS.items()
            )
        )

    def test_half_hour_and_full_day(self):
        frame = bars()
        frame.loc[:41, "close"] = "9.90"
        frame.loc[1:42, "open"] = "9.90"
        frame.loc[:42, "low"] = "9.90"
        frame.loc[:41, "amount"] = "198000"
        ref = [1000, 1000, 990, 1000, 960000, 42 * 198000 + 6 * 200000]
        row = extract(frame, ref)
        self.assertTrue(row["strict"])
        self.assertAlmostEqual(row.m_open_ret, -0.01)
        self.assertAlmostEqual(row.m_close_ret, 10 / 9.90 - 1)
        self.assertAlmostEqual(row.m_vwap_gap, 9600000 / ref[5] - 1)
        self.assertAlmostEqual(row.m_flow, 2000 / ref[5])
        self.assertAlmostEqual(row.m_tail_flow, 1 / 6)
        self.assertAlmostEqual(row.m_absorb, 1 / 6)
        self.assertAlmostEqual(row.m_consistency, 0)
        ret = np.zeros(48)
        ret[0], ret[42] = -0.01, 10 / 9.90 - 1
        self.assertAlmostEqual(
            row.m_vol_corr, np.corrcoef(ret, np.log1p(frame.amount.astype(float)))[0, 1]
        )
        self.assertAlmostEqual(row.m_downside, 1e-4 / np.dot(ret, ret))

    def test_future_independence(self):
        first = bars(PREVIOUS)
        baseline = mf.extract(first, CODE, [PREVIOUS], {PREVIOUS: reference()})
        for new in [bars(), bars().assign(volume="0"), bars().iloc[:-1]]:
            longer = mf.extract(
                pd.concat([first, new]),
                CODE,
                [PREVIOUS, DAY],
                {PREVIOUS: reference(), DAY: reference()},
            )
            pd.testing.assert_frame_equal(longer.iloc[:1], baseline, check_exact=True)


class TestLibrary(unittest.TestCase):
    def test_signal_universe(self):
        keys = pd.DataFrame(
            {"signal": ["2024-12-27", "2025-01-03", PREVIOUS, DAY], "code": [CODE] * 4}
        )
        jobs = list(source.batch_keys(keys, "2025-01-03"))
        self.assertEqual(
            jobs,
            [
                (CODE, PREVIOUS, DAY, [PREVIOUS, DAY]),
                (CODE, "2025-01-03", "2025-01-03", ["2025-01-03"]),
            ],
        )

    def test_local_cache_and_immutable_snapshot(self):
        first = "2026-10-16"
        roster = pd.DataFrame(
            {
                "signal": [PREVIOUS, DAY],
                "code": [CODE] * 2,
                "sample": ["recent", "snapshot"],
            }
        )
        daily = {CODE: {day: reference() for day in [PREVIOUS, DAY]}}
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            base = root / "minutes"
            with (
                patch.object(source, "BASE", base),
                patch.object(lib, "BASE", base),
                patch.object(lib, "LIBRARY", base / "library"),
                patch.object(lib, "ROOT", root),
                patch.object(lib, "_base", return_value=roster),
                patch.object(lib, "_daily", return_value=daily),
                patch.object(
                    source,
                    "request",
                    return_value=pd.concat([bars(PREVIOUS), bars().iloc[:-1]]),
                ) as request,
                patch.object(
                    source, "connect", side_effect=AssertionError("network used")
                ),
            ):
                with self.assertRaisesRegex(ValueError, "尚缺"):
                    lib.build(first)
                self.assertTrue(source.download(CODE, PREVIOUS, DAY))
                self.assertFalse(source.download(CODE, PREVIOUS, DAY))
                request.assert_called_once_with(
                    source.bs.query_history_k_data_plus,
                    CODE,
                    source.COLS,
                    PREVIOUS,
                    DAY,
                    frequency="5",
                    adjustflag="3",
                )
                meta = lib.build(first)
                self.assertEqual(meta["rows"], 2)
                self.assertEqual(meta["valid"], 1)
                self.assertEqual(meta["reasons"], {"count": 1})
                table, registry, audit = lib.load()
                self.assertEqual(audit, meta)
                self.assertEqual(list(table), ["signal", "code"] + list(registry))
                self.assertTrue(table.iloc[1, 2:].isna().all())
                registry["m_flow"]["direction"] = -1
                self.assertEqual(mf.FACTORS["m_flow"]["direction"], 1)
                self.assertEqual(lib.verify(), meta)
                self.assertEqual(lib.build(first), meta)
                path = source.source_path(CODE, PREVIOUS, DAY)
                path.write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "摘要不一致"):
                    lib.verify()
                (root / meta["audit_file"]).write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "核对失败"):
                    lib.load()

    def test_shadow_independent(self):
        day = source.SHADOW_DAY
        roster = pd.DataFrame({"signal": [day], "code": [CODE], "sample": ["shadow"]})
        daily = pd.DataFrame(
            [[day, CODE, True, True, *reference()]],
            columns=["date", "code", "tradestatus", "open_active", *lib.DAILY],
        )
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            base = root / "minutes"
            with (
                patch.object(source, "BASE", base),
                patch.object(lib, "BASE", base),
                patch.object(lib, "LIBRARY", base / "library"),
                patch.object(lib, "ROOT", root),
                patch.object(lib, "shadow_inputs", return_value=(roster, daily)),
                patch.object(lib, "_base", side_effect=AssertionError("history used")),
                patch.object(source, "request", return_value=bars(day)),
            ):
                source.download(CODE, day, day)
                self.assertFalse((base / "raw").exists())
                meta = lib.build_shadow()
                self.assertEqual(meta["purpose"], "shadow")
                self.assertEqual(meta["shadow_session"], "2026-12-28")
                self.assertEqual(meta["prior"], source.SHADOW_PRIOR)
                self.assertEqual(lib.verify_shadow(), meta)
                table, _, _ = lib.shadow()
                self.assertEqual(table.signal.tolist(), [day])
                self.assertFalse((base / "library").exists())
                with self.assertRaises(ValueError):
                    lib.load()
                with self.assertRaises(ValueError):
                    lib.verify(day)
                with self.assertRaises(ValueError):
                    lib.build(day)

    def test_exact_page_multiple(self):
        dates = pd.bdate_range("2025-01-03", periods=125).strftime("%Y-%m-%d").tolist()
        frame = pd.concat([bars(d) for d in dates], ignore_index=True)
        daily = pd.DataFrame({"date": dates, "tradestatus": True})
        with patch.object(pd, "read_parquet", return_value=daily):

            def complete(b):
                return source.full_page_complete(b, CODE, dates[0], dates[-1])

            self.assertTrue(complete(frame))
            self.assertFalse(complete(frame.iloc[:4000]))
            frame.loc[5999, "time"] = frame.loc[5998, "time"]
            self.assertFalse(complete(frame))

    def test_source_lock(self):
        with (
            tempfile.TemporaryDirectory() as scratch,
            patch.object(source, "BASE", Path(scratch)),
            source.serial_access(),
            self.assertRaises(RuntimeError),
            source.serial_access(),
        ):
            self.fail("second writer")


if __name__ == "__main__":
    unittest.main()
