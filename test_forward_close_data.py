"""Closing recovery is read-only, dated and independent of any execution journal."""

import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import call, patch

import pandas as pd

from forward import BENCH
from forward import close_data as c
from forward.util import digest, dump, read

DAY = "2026-12-30"
LAST = "2026-12-25"
A = "sh.600000"
B = "sz.000001"
ARCHIVE = c.daily.BASE / LAST


def sample(_fn, code, fields, start, end, **kwargs):
    row = {
        "date": start,
        "code": code,
        "open": "10.8300",
        "high": "11.0000",
        "low": "10.8100",
        "close": "10.9000",
        "preclose": "10.8100",
        "volume": "40113771",
        "amount": "438503616.5600",
    }
    if code == BENCH:
        row.update(
            open="3918.1456",
            high="3945.1787",
            low="3900.6755",
            close="3902.8422",
            preclose="3929.4973",
        )
    else:
        row.update(adjustflag="3", tradestatus="1", isST="0")
    return pd.DataFrame([row], columns=fields.split(","))


class CloseTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(c, "BASE", folder / "close_data"))
        self.enterContext(patch.object(c.daily, "BASE", folder / "daily"))
        self.session = self.enterContext(
            patch.object(c.daily, "_public_session", side_effect=nullcontext)
        )
        self.request = self.enterContext(patch.object(c, "request", side_effect=sample))
        self.now = self.enterContext(
            patch.object(
                c.clock, "now", return_value=c.clock.parse(DAY + "T15:10:00+08:00")
            )
        )

    def test_require_session_and_actual_close_before_io(self):
        for day in ["2026-12-26", "2026-12-31", "2027-01-01", "../2026-12-25"]:
            with self.subTest(day=day), self.assertRaises(ValueError):
                c.verified_close(day, [A], fetch=True)
        self.now.return_value = c.clock.parse(DAY + "T14:59:59+08:00")
        with self.assertRaises(ValueError):
            c.verified_close(DAY, [A], fetch=True)
        self.session.assert_not_called()
        self.assertFalse(c.BASE.exists())

    def test_no_data_or_invalid_symbols_do_not_connect(self):
        with self.assertRaises(ValueError):
            c.verified_close(DAY, [A])
        for values in [A, [A, A], [A, 1], ["sh.000001"], ["../bad"]]:
            with self.assertRaises(ValueError):
                c.verified_close(DAY, values, fetch=True)
        self.session.assert_not_called()
        self.assertFalse(c.BASE.exists())

    def test_exact_single_day_unadjusted_offline_replay_and_extension(self):
        result = c.verified_close(DAY, [A], fetch=True)
        self.assertEqual(result["source"], "BaoStock/close_data")
        self.assertEqual(result["day"], DAY)
        self.assertEqual(
            result["prices"],
            {BENCH: {"prev": 392950, "last": 390284}, A: {"prev": 1081, "last": 1090}},
        )
        self.assertEqual(
            self.request.call_args_list,
            [
                call(
                    c.bs.query_history_k_data_plus,
                    code,
                    fields,
                    DAY,
                    DAY,
                    frequency="d",
                    adjustflag="3",
                )
                for code, fields in [(BENCH, c.FIELDS), (A, c.STOCK_FIELDS)]
            ],
        )
        hashes = {}
        for code in [BENCH, A]:
            evidence = read(c.BASE / DAY / f"{code}.json")
            self.assertEqual(evidence["record"]["retrieved"], DAY + "T15:10:00+08:00")
            hashes[code] = digest(evidence["record"])
        self.assertEqual(result["sha256"], digest(hashes))
        self.assertEqual(result, c.verified_close(DAY, [A, BENCH]))
        self.assertEqual(result, c.verified_close(DAY, [A], fetch=True))
        self.assertEqual(set(c.verified_close(DAY, [])["prices"]), {BENCH})
        self.assertEqual(self.session.call_count, 1)
        self.assertEqual(
            set(c.verified_close(DAY, [A, B], fetch=True)["prices"]), {A, B, BENCH}
        )
        self.assertEqual(self.request.call_count, 3)
        self.assertEqual(result, c.verified_close(DAY, [A]))

    def test_stale_incomplete_suspended_or_missing_prev_fail_closed(self):
        for bad in [
            {"date": LAST},
            {"code": B},
            {"preclose": ""},
            {"preclose": "0"},
            {"close": "10.909"},
            {"close": "19.0000"},
            {"tradestatus": "0"},
            {"adjustflag": "2"},
            {"volume": "0"},
            {"amount": "NaN"},
        ]:

            def wrong(*args, bad=bad, **kwargs):
                f = sample(*args, **kwargs)
                return f.assign(**bad) if args[1] == A else f

            self.request.side_effect = wrong
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                c.verified_close(DAY, [A], fetch=True)
            self.assertFalse((c.BASE / DAY / f"{A}.json").exists())
        self.request.side_effect = lambda *a, **kw: pd.concat([sample(*a, **kw)] * 2)
        with self.assertRaises(ValueError):
            c.verified_close(DAY, [A], fetch=True)
        self.request.side_effect = sample
        self.assertEqual(
            c.verified_close(DAY, [A], fetch=True)["prices"][A]["last"], 1090
        )

    def test_changed_raw_or_implausible_capture_time_refuses_even_with_fetch(self):
        c.verified_close(DAY, [A], fetch=True)
        path = c.BASE / DAY / f"{A}.json"
        orig = read(path)
        orig["record"]["row"]["close"] = "10.8200"
        dump(path, orig)
        with self.assertRaises(ValueError):
            c.verified_close(DAY, [A], fetch=True)
        for stamp in [
            DAY + "T14:59:30+08:00",
            DAY + "T16:00:00+08:00",
            DAY + "T15:01:00",
        ]:
            orig["record"]["retrieved"] = stamp
            orig["sha256"] = digest(orig["record"])
            dump(path, orig)
            with self.assertRaises(ValueError):
                c.verified_close(DAY, [A], fetch=True)
        self.assertEqual(self.session.call_count, 1)

    def test_published_but_damaged_weekly_snapshot_does_not_fallback(self):
        dump(c.daily.BASE / DAY / "manifest.json", {})
        with (
            patch.object(c.daily, "read", side_effect=ValueError("损坏")),
            self.assertRaises(ValueError),
        ):
            c.verified_close(DAY, [A], fetch=True)
        frame = pd.DataFrame(
            [
                {
                    "code": code,
                    "date": DAY,
                    "tradestatus": (code == BENCH),
                    "close": 1000,
                    "preclose": 980,
                    "volume": 1000,
                    "amount": 10000,
                }
                for code in [A, BENCH]
            ]
        )
        with patch.object(
            c.daily, "read", return_value=(frame, None, {"day": DAY, "adjustment": "3"})
        ):
            for names in [[A], [B]]:
                with self.assertRaises(ValueError):
                    c.verified_close(DAY, names, fetch=True)
        self.session.assert_not_called()
        self.assertFalse(c.BASE.exists())

    def test_pinned_sources_cannot_be_silently_replaced(self):
        for bad in ["other", "BaoStock/daily"]:
            with self.assertRaises(ValueError):
                c.verified_close(DAY, [A], fetch=True, source=bad)
        self.session.assert_not_called()
        saved = c.verified_close(DAY, [A], fetch=True)
        dump(c.daily.BASE / DAY / "manifest.json", {})
        with patch.object(c.daily, "read", side_effect=AssertionError("不能切换来源")):
            self.assertEqual(saved, c.verified_close(DAY, [A], source=saved["source"]))
            with self.assertRaises(ValueError):
                c.verified_close(DAY, [B], source=saved["source"])
        self.assertEqual(self.session.call_count, 1)

    @unittest.skipUnless((ARCHIVE / "manifest.json").exists(), "未安装 12/25 快照")
    def test_real_archive_vs_independent_local_raw(self):
        with patch.object(c.daily, "BASE", ARCHIVE.parent):
            actual = c.verified_close(LAST, [A, B], fetch=True)
        self.assertEqual(actual["source"], "BaoStock/daily")
        self.assertEqual(actual["sha256"], c.daily.sha(ARCHIVE / "manifest.json"))
        self.assertEqual(actual["prices"][B], {"prev": 1206, "last": 1206})
        self.session.assert_not_called()
        self.assertFalse(c.BASE.exists())

        def from_raw(fn, code, fields, start, end, **kwargs):
            raw = c.daily._parquet(ARCHIVE / "raw" / f"{code}.parquet")
            return raw.loc[raw.date.eq(start), fields.split(",")]

        self.request.side_effect = from_raw
        replay = c.verified_close(LAST, [A, B], fetch=True)
        self.assertEqual(actual["prices"], replay["prices"])
        self.assertEqual(replay, c.verified_close(LAST, [A, B]))
        self.assertNotEqual(actual["sha256"], replay["sha256"])
        with patch.object(c.daily, "BASE", ARCHIVE.parent):
            self.assertEqual(
                replay, c.verified_close(LAST, [A, B], source=replay["source"])
            )
            self.assertEqual(
                actual, c.verified_close(LAST, [A, B], source=actual["source"])
            )
