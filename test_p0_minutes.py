"""Synthetic signal-day minute fixtures, independent of outcomes and local caches."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from p0 import minutes as m

A, B, C = "2026-11-27", "2026-12-04", "2026-12-11"
CODE = "sh.600000"


def bars(day=A):
    return pd.DataFrame(
        {
            "date": day,
            "time": [day.replace("-", "") + t for t in m.ENDS],
            "code": CODE,
            "adjustflag": "3",
            "open": 10.0,
            "close": 10.0,
            "volume": 1.0,
            "amount": 10.0,
        }
    )


def path_example():
    frame = bars()
    frame.loc[0, ["close", "amount", "volume"]] = [12, 20, 2]
    frame.loc[24:, ["open", "close", "amount"]] = 11
    return frame


def calculate(frame, prior=0.0):
    raw = frame.to_parquet(index=False)
    return m._calculate(m._panel(raw, CODE, [A]), np.array([prior]))[0]


class TestMinuteMath(unittest.TestCase):
    def test_known_path(self):
        # Up 20, down 10, then up 11 immediately after lunch. The AM VWAP is
        # 250/25, PM VWAP 264/24. Removing bar 1 retains bar 2's original sign.
        self.assertEqual(
            {k: v[2] for k, v in m.FACTORS.items()},
            {
                "i_pm_shift": 1,
                "i_trim_flow": 1,
                "i_reversal": -1,
                "i_up_breadth": 1,
                "i_vwap_shift": 1,
            },
        )
        np.testing.assert_allclose(
            calculate(path_example(), 21 / 514),
            [11 / 264 - 10 / 250, 1 / 494, 1 / 6, 1 / 48, 0.1],
            atol=1e-14,
        )
        with self.assertRaisesRegex(ValueError, "复算"):
            calculate(path_example(), 0)

    def test_tied_peak_and_flat_day(self):
        np.testing.assert_allclose(calculate(bars()), [0, 0, np.nan, 0, 0])
        frame = bars()
        frame.loc[0, "close"] = 9
        # All amounts tie. Drop the first (down) bar. The next rise is a reversal.
        np.testing.assert_allclose(calculate(frame), [0, 1 / 47, 1 / 9, 0, 0])

    def test_lunch_and_close(self):
        for idx in [22, 23, 24, 46, 47]:
            with self.subTest(idx=idx):
                frame = bars()
                frame.loc[idx, ["close", "amount", "volume"]] = [9, 20, 2]
                if idx < 47:
                    frame.loc[idx + 1 :, "close"] = 8
                result = calculate(frame, (-20 if idx == 47 else -30) / 490)
                if idx in (23, 47):
                    self.assertTrue(np.isnan(result[2]))
                else:
                    self.assertAlmostEqual(result[2], -1 / 9)

    def test_zero_amount(self):
        frame = path_example()
        frame.loc[1, ["volume", "amount"]] = 0
        values = calculate(frame, 31 / 504)
        self.assertTrue(np.isnan(values[2]))
        self.assertAlmostEqual(values[3], 2 / 47)
        for ids in [
            range(48),
            range(24),
            range(24, 48),
            range(4),
            range(44, 48),
            range(8, 33),
        ]:
            frame = bars()
            frame.loc[ids, ["volume", "amount"]] = 0
            with self.assertRaisesRegex(ValueError, "价量"):
                calculate(frame)

    def test_invalid_numeric_inputs(self):
        for field, value in [
            ("open", 0),
            ("close", np.inf),
            ("volume", 0),
            ("amount", np.nan),
            ("amount", 0),
            ("amount", -1),
            ("amount", np.inf),
        ]:
            frame = bars()
            frame.loc[0, field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                calculate(frame)

    def test_timestamps_day_and_code(self):
        for field, value in [
            ("time", "20261127120000000"),
            ("time", "20261204093500000"),
            ("time", "20261127094000000"),
            ("time", None),
            ("date", B),
            ("code", "sz.000001"),
            ("adjustflag", "2"),
        ]:
            frame = bars()
            frame.loc[0, field] = value
            with (
                self.subTest(field=field, value=value),
                self.assertRaisesRegex(ValueError, "错位"),
            ):
                calculate(frame)
        for frame in [
            bars().iloc[1:],
            bars().iloc[::-1],
            pd.concat([bars(), bars().tail(1)]),
        ]:
            with self.assertRaisesRegex(ValueError, "错位"):
                calculate(frame)

    def test_other_days_do_not_change_signal(self):
        for other in [bars(B), bars(B).assign(amount=np.inf), bars(B).tail(1)]:
            actual = calculate(pd.concat([path_example(), other]), 21 / 514)
            np.testing.assert_array_equal(actual, calculate(path_example(), 21 / 514))


class TestMinuteBuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(patch.object(m.source, "BASE", root))
        self.path = m.source.source_path(CODE, A, C)
        self.path.parent.mkdir(parents=True)
        # B has a valid-looking path but was rejected on daily OHLC reconciliation.
        pd.concat([path_example(), bars(B), bars(C)]).to_parquet(self.path, index=False)
        self.library = root / "library" / m.source.START
        self.library.mkdir(parents=True)
        audit = pd.DataFrame(
            {
                "signal": [A, B, C],
                "code": CODE,
                "sample": "recent",
                "rows": 48,
                "reason": ["ok", "daily_close", "ok"],
                "strict": [False, False, True],
                "m_flow": [21 / 514, np.nan, 0],
            }
        )
        table = self.library / "table.parquet"
        audit.to_parquet(table, index=False)
        manifest = {
            "summary": {"sha256": hashlib.sha256(table.read_bytes()).hexdigest()},
            "inputs": [
                {
                    "file": self.path.relative_to(root).as_posix(),
                    "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                }
            ],
        }
        raw = json.dumps(manifest).encode()
        (self.library / "manifest.json").write_bytes(raw)
        self.enterContext(
            patch.dict(m.MANIFEST_SHA, {False: hashlib.sha256(raw).hexdigest()})
        )
        self.rows = audit[["signal", "code", "strict", "m_flow"]].rename(
            columns={"strict": "_strict"}
        )

    def test_rejected_rows_order_and_prefix(self):
        rows = self.rows.iloc[[2, 0, 1]].copy()
        rows.index = [9, 9, -4]
        result = m.build(rows)
        self.assertEqual(result.columns.tolist(), list(m.FACTORS))
        self.assertIsInstance(result.index, pd.RangeIndex)
        self.assertTrue(result.iloc[2].isna().all())
        np.testing.assert_array_equal(result.iloc[0], calculate(bars()))
        np.testing.assert_array_equal(
            result.iloc[1], calculate(path_example(), 21 / 514)
        )
        pd.testing.assert_frame_equal(
            m.build(self.rows.iloc[:1]),
            result.iloc[[1]].reset_index(drop=True),
            check_exact=True,
        )

    def test_no_read_for_rejected(self):
        with patch.object(m, "_panel", side_effect=AssertionError):
            self.assertTrue(m.build(self.rows.iloc[[1]]).isna().all(axis=None))

    def test_shadow_isolation(self):
        day = m.source.SHADOW_DAY
        path = m.source.source_path(CODE, day, day)
        path.parent.mkdir(parents=True)
        bars(day).to_parquet(path, index=False)
        shadow = self.rows.iloc[[2]].assign(signal=day)
        audit = shadow.rename(columns={"_strict": "strict"}).assign(
            sample="shadow", reason="ok", rows=48
        )
        sources = {
            path.relative_to(m.source.BASE).as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        }
        with patch.object(m, "_archive", return_value=(audit, sources)) as archive:
            result = m.build(shadow, shadow=True)
            archive.assert_called_once_with(True)
            np.testing.assert_array_equal(result.iloc[0], calculate(bars()))
            with self.assertRaisesRegex(ValueError, "错位"):
                m.build(self.rows.iloc[[2]], shadow=True)

    def test_alignment(self):
        for wrong in [
            self.rows.iloc[[0, 0]],
            self.rows.assign(code="sz.000001"),
            self.rows.assign(_strict=True),
            self.rows.assign(m_flow=0),
            self.rows.iloc[[0]].assign(signal=m.source.SHADOW_DAY),
        ]:
            with self.assertRaises(ValueError):
                m.build(wrong)

    def test_tampered_inputs(self):
        for target in [
            self.path,
            self.library / "table.parquet",
            self.library / "manifest.json",
        ]:
            raw = target.read_bytes()
            target.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "摘要"):
                m.build(self.rows)
            target.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
