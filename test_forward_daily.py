"""Date cutoffs, missing history, exact money units and verifiable incremental daily snapshots."""

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from forward import daily as d
from forward.clock_cn import CN

LAST = "2026-12-25"
DAYS = ["2026-12-22", "2026-12-23", "2026-12-24", LAST]
CODE = "sh.600000"


def source(code=CODE, days=DAYS):
    frame = pd.DataFrame(
        {
            "date": days,
            "code": code,
            "open": "10.12",
            "high": "10.20",
            "low": "10.00",
            "close": "10.15",
            "preclose": "10.05",
            "volume": "206000",
            "amount": "2090900.0",
        }
    )
    if code == d.BENCH:
        return frame.assign(open="10.105", close="10.1549")
    return frame.assign(
        adjustflag="3",
        tradestatus="1",
        isST="0",
        turn="0.15",
        peTTM="4.75",
        pbMRQ="0.55",
        psTTM="",
        pcfNcfTTM="-2.25",
    )


def new_panel(days):
    return d._normalize(source(days=days), source(d.BENCH, days))


def names():
    return pd.DataFrame(
        {
            "code": [f"sh.{600000 + i}" for i in range(300)],
            "updateDate": ["2026-12-21"] * 300,
            "code_name": ["公司"] * 300,
        }
    )


class Cutoffs(unittest.TestCase):
    def test_weekend_unknown_dates_and_clock(self):
        with patch.object(
            d, "now", return_value=datetime(2026, 12, 25, 14, 59, 59, tzinfo=CN)
        ):
            for day in [
                LAST,
                "2026-12-26",
                "2026-12-28",
                "2026-12-11",
                "../2026-12-11",
            ]:
                with self.subTest(day=day), self.assertRaises(ValueError):
                    d._days(day)
        with patch.object(
            d, "now", return_value=datetime(2027, 1, 4, 15, 1, tzinfo=CN)
        ):
            ds = d._days("2027-01-04")
            self.assertEqual(len(ds), 298)
            self.assertEqual(ds[-3:], ["2026-12-30", "2026-12-31", "2027-01-04"])

    def test_official_list_requires_single_date_market_and_unique_names(self):
        rows = [
            ["20261225", "000300", "", "", str(600000 + i), "", "", "上海证券交易所"]
            for i in range(300)
        ]
        x = pd.DataFrame(rows)
        with patch.object(pd, "read_excel", return_value=x):
            names_, date_ = d._official("offline")
            self.assertEqual((names_, date_), (set(names().code), LAST))
        for column, value in [
            (0, "20261224"),
            (1, "000905"),
            (4, "600003"),
            (7, "深圳证券交易所"),
        ]:
            bad = x.copy()
            bad.iloc[0, column] = value
            with (
                patch.object(pd, "read_excel", return_value=bad),
                self.assertRaises(ValueError),
            ):
                d._official("offline")

    def test_roster_requires_announcement_and_current_mandatory_in_new_year(self):
        vendor = names()
        event = SimpleNamespace(known="2026-11-27", effective="2026-12-14")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(d, "plan", return_value=(event, None, set(vendor.code))),
        ):
            root = Path(tmp)
            self.assertEqual(
                d._roster(root, LAST, vendor)[1]["membership_day"], "2026-12-21"
            )
            for v in (
                vendor.iloc[1:],
                vendor.assign(code=CODE),
                vendor.assign(updateDate="2026-12-26"),
                vendor.assign(updateDate="2026-12-11"),
                vendor.assign(code_name=""),
                vendor.assign(code=vendor.code.replace(CODE, "sh.609999")),
            ):
                with self.assertRaises(ValueError):
                    d._roster(root, LAST, v)
            with self.assertRaises(ValueError):
                d._roster(root, "2027-01-04", vendor)
            (root / "official.xls").touch()
            with (
                patch.object(d, "_source"),
                patch.object(d, "_official", return_value=(set(vendor.code), LAST)),
                self.assertRaises(ValueError),
            ):
                d._roster(root, "2027-01-04", vendor)

    def test_future_or_missing_industry_is_rejected(self):
        vendor = names()
        good = vendor.assign(
            industry="J66货币金融服务", industryClassification="证监会行业分类"
        )
        with patch.object(d, "_roster", return_value=(vendor, {})):
            _, info = d._members(None, LAST, good)
            self.assertEqual(info["industry_day"], "2026-12-21")
            for bad in [
                good.iloc[1:],
                good.assign(updateDate=LAST),
                good.assign(industry=""),
                good.assign(updateDate=""),
                good.assign(industryClassification="其他"),
            ]:
                with self.assertRaises(ValueError):
                    d._members(None, LAST, bad)


class DatedBars(unittest.TestCase):
    def test_unadjusted_daily_keys_exact_sessions_and_ticker(self):
        f = source()
        d._keys(f, CODE, DAYS)
        for v in [
            f.iloc[:-1],
            f.iloc[::-1],
            f.iloc[[0, 0, 2, 3]],
            f.assign(adjustflag="2"),
            f.assign(code="sh.600004"),
            f.drop(columns="preclose"),
        ]:
            with self.assertRaises(ValueError):
                d._keys(v, CODE, DAYS)
        prior = {"day": DAYS[-2], "codes": {CODE}}
        self.assertEqual(d._expected(CODE, DAYS, {CODE: DAYS[1]}, prior), DAYS[-2:])
        self.assertEqual(
            d._expected("sz.000001", DAYS, {"sz.000001": DAYS[1]}, prior), DAYS[1:]
        )

    def test_units_missing_values_halting_and_index_rounding(self):
        stocks = source()
        stocks.loc[1, ["volume", "amount", "tradestatus"]] = ["", "", "0"]
        stocks.loc[3, "isST"] = "1"
        panel = d._normalize(stocks, source(d.BENCH))
        ix = panel[panel.code == d.BENCH].iloc[0]
        self.assertEqual((ix.open, ix.close), (1011, 1015))
        fresh = panel[panel.code == CODE]
        q = fresh.iloc[0]
        self.assertEqual(
            (q.open, q.close, q.preclose, q.volume, q.amount),
            (1012, 1015, 1005, 206000, 2090900),
        )
        self.assertEqual((q.turn, q.peTTM, q.pcfNcfTTM), (0.15, 4.75, -2.25))
        self.assertTrue(pd.isna(q.psTTM))
        self.assertTrue(fresh.iloc[-1].isST)
        halt = fresh.iloc[1]
        self.assertFalse(halt.tradestatus or halt.open_active)
        self.assertTrue(pd.isna(halt.turn))
        self.assertEqual((halt.volume, halt.amount), (0, 0))

    def test_bad_active_prices_volume_and_valuation_are_rejected(self):
        for k, v in [
            ("open", "10.123"),
            ("high", "10.00"),
            ("volume", "100.5"),
            ("amount", ""),
            ("turn", "-0.2"),
            ("peTTM", "inf"),
            ("isST", "9"),
        ]:
            stocks = source()
            stocks.loc[0, k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                d._normalize(stocks, source(d.BENCH))

    def test_append_only_overlap_does_not_replace_published_valuations(self):
        old = new_panel(DAYS[:3])
        prior = {"day": DAYS[2], "bars": old, "codes": {CODE, d.BENCH}}
        extension = new_panel(DAYS[2:])
        extension.loc[extension.code.eq(CODE), "peTTM"] = 6.5
        combined = d._combine(DAYS[1], extension, prior, LAST, [CODE, d.BENCH])
        fresh = combined[combined.code == CODE]
        self.assertEqual(fresh.peTTM.tolist(), [4.75, 4.75, 6.50])
        self.assertEqual(fresh.date.tolist(), DAYS[1:])
        for broken in [extension.assign(close=1001), extension[extension.date == LAST]]:
            with self.assertRaises(ValueError):
                d._combine(DAYS[1], broken, prior, LAST, [CODE, d.BENCH])

    def test_membership_change_does_not_copy_removed_history_or_lose_new_names(self):
        old = new_panel(DAYS[:3])
        prior = {"day": DAYS[2], "bars": old, "codes": {CODE, d.BENCH}}
        fresh = source("sz.000001", DAYS[1:])
        tail = d._normalize(fresh, source(d.BENCH, DAYS[2:]))
        full = d._combine(DAYS[1], tail, prior, LAST, ["sz.000001", d.BENCH])
        self.assertEqual(set(full.code), {"sz.000001", d.BENCH})
        self.assertEqual(len(full), 6)
        for _, g in full.groupby("code"):
            self.assertEqual(g.date.tolist(), DAYS[1:])

    def test_grid_starts_at_ipo_and_detects_every_internal_hole(self):
        stock = names()
        ipo = dict.fromkeys(stock.code, DAYS[0])
        ipo[CODE] = DAYS[1]
        pair = new_panel(DAYS)
        base = pair[pair.code == CODE]
        xs = [pair[pair.code == d.BENCH]] + [
            base.assign(code=code) for code in stock.code
        ]
        frame = pd.concat(xs, ignore_index=True)
        short = frame[~(frame.code.eq(CODE) & frame.date.eq(DAYS[0]))]
        self.assertEqual(d._verify_grid(short, stock, DAYS, ipo), {CODE: 3})
        for bad in [
            frame,
            short.iloc[:-1],
            pd.concat([short, short.tail(1)]),
            short.iloc[::-1],
        ]:
            with self.assertRaises(ValueError):
                d._verify_grid(bad, stock, DAYS, ipo)

    def test_unpublished_or_corrupt_capture_cannot_be_read(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(d, "BASE", Path(tmp)):
            with self.assertRaises(FileNotFoundError):
                d.read(LAST)
            path = Path(tmp) / LAST / "raw" / "example.parquet"
            d.checkpoint(path, source)
            d._parquet(path)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                d._parquet(path)
            with self.assertRaises((FileNotFoundError, ValueError)):
                d.build(LAST)
            self.assertFalse((path.parent.parent / "manifest.json").exists())


@unittest.skipUnless((d.BASE / LAST / "manifest.json").exists(), "待公开原件采集结束")
class CompletedArchive(unittest.TestCase):
    def test_offline_rebuild_and_no_forward_effects(self):
        before = d.sha(d.BASE / LAST / "manifest.json")
        with patch.object(d, "connect", side_effect=AssertionError("只允许离线复核")):
            meta = d.build(LAST, download=True)
            bars, st, info = d.read(LAST)
        self.assertEqual(meta, info)
        self.assertEqual(info["sha256"], before)
        self.assertEqual(
            (info["day"], info["official_day"], info["industry_day"]),
            (LAST, LAST, "2026-12-21"),
        )
        self.assertEqual(info["sessions"], 298)
        self.assertEqual(st.industry.nunique(), 39)
        self.assertEqual(set(st.code), d.plan()[2])
        self.assertEqual(bars[bars.date == LAST].code.nunique(), 301)
        self.assertEqual(
            info["short_history"],
            {"sh.688783": 285, "sz.001248": 121, "sz.001280": 259, "sz.001399": 125},
        )
        self.assertEqual(
            len(bars), 301 * 298 - sum(298 - n for n in info["short_history"].values())
        )
        self.assertFalse((bars.date > LAST).any())
        self.assertIsNone(info["parent_day"])

    def test_modified_manifest_inputs_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(d, "BASE", Path(temp)):
            root = Path(temp) / LAST
            root.mkdir()
            (root / "raw").mkdir()
            d.write_json(
                root / "manifest.json",
                {
                    "meta": {"version": d.VERSION, "day": LAST, "days": d._days(LAST)},
                    "raw": {"missing.parquet": "not a real hash"},
                },
            )
            with self.assertRaises(ValueError):
                d.read(LAST)

    def test_against_existing_market_history_and_source_example(self):
        bars, _, info = d.read(LAST)
        old = pd.read_parquet(d.RAW.parent / "all" / "bars.parquet")
        common = bars.merge(
            old, on=["date", "code"], suffixes=["", "_old"], validate="1:1"
        )
        self.assertGreater(len(common), 70000)
        self.assertEqual(common.date.max(), "2026-12-11")
        for field in d.COMPARE[2:]:
            with self.subTest(field=field):
                self.assertTrue(common[field].eq(common[field + "_old"]).all())
        snap = bars[bars.date == LAST].set_index("code")
        self.assertEqual(snap.loc[CODE, "close"], 1090)
        self.assertEqual(snap.loc[d.BENCH, "close"], 390284)
        self.assertEqual(info["active"], snap.tradestatus.sum() - 1)
