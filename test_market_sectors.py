"""Read-only historical validation and tiny, isolated increment simulations."""

import csv
import io
import json
import subprocess
import unittest
from collections import Counter
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from forward.clock_cn import parse
from market_cycle import boards, report, sectors, source

FRI = "2026-12-25"
MON = "2026-12-28"
SUN = parse("2026-12-27T22:36:00+08:00")
AT = parse("2026-12-28T16:30:00+08:00")
HISTORY = ["2024-01-02", "2026-12-24", FRI]


def mock_bytes(c, days, prices, **edits):
    data = []
    for i, (d, p) in enumerate(zip(days, prices, strict=True)):
        data.append(
            {
                "tradeDate": d.replace("-", ""),
                "indexCode": c,
                "indexNameCnAll": sectors.FULL[c],
                "indexNameCn": sectors.SHORT[c],
                "close": p,
                "high": None,
                "low": None,
                "open": None,
                "change": p - prices[i - 1] if i else 0,
                **edits,
            }
        )
    return json.dumps({"code": "200", "data": data, "success": True}).encode()


class SectorSource(unittest.TestCase):
    def test_catalogue(self):
        self.assertEqual(sectors.doc_check(), 77)
        self.assertEqual(
            Counter(r["level"] for r in sectors.ROWS.values()),
            {1: 11, 2: 31, 3: 30, 4: 5},
        )
        self.assertEqual(len(report.LABELS), 86)
        self.assertEqual(sectors.ROWS["H30187"]["former"], "化学制品")
        self.assertEqual(sectors.NAMES["H30187"], "化工")
        self.assertEqual(sectors.SHORT["H30187"], "全指化工")

    def test_require_closes_and_change(self):
        c = "H30164"
        self.assertEqual(
            sectors.decode(mock_bytes(c, HISTORY, [8, 10, 12]), c, HISTORY),
            [800, 1000, 1200],
        )
        for kw in (
            {"open": 10},
            {"close": 0},
            {"high": 100},
            {"change": None},
            {"change": 1},
            {"tradeDate": "20261224"},
            {"indexNameCnAll": "其他行业"},
            {"indexCode": "H30166"},
        ):
            with self.assertRaises(ValueError):
                sectors.decode(mock_bytes(c, HISTORY, [8, 10, 12], **kw), c, HISTORY)

    def test_prelaunch_relative_check_is_narrow(self):
        dates = ["2026-08-13", "2026-08-14"]
        c = "932588"
        kw = {"change": None, "consNumber": None, "changePct": 10}
        self.assertEqual(
            sectors.decode(mock_bytes(c, dates, [10, 11], **kw), c, dates), [1000, 1100]
        )
        for k, ds, row in (
            (c, dates, {"changePct": 9.5}),
            (c, dates, {"consNumber": 5}),
            ("H30179", dates, {}),
            (c, ["2026-08-14", "2026-08-17"], {}),
        ):
            with self.assertRaises(ValueError):
                sectors.decode(mock_bytes(k, ds, [10, 11], **{**kw, **row}), k, ds)

    def test_same_day_clock_rollback(self):
        clock = iter([SUN, SUN, SUN - timedelta(seconds=1)])
        with TemporaryDirectory() as tmp, patch.object(sectors, "doc_check"):
            with self.assertRaisesRegex(ValueError, "回拨"):
                sectors.collect(
                    FRI,
                    root=Path(tmp),
                    getter=lambda *_: b"[]",
                    clock=lambda: next(clock),
                )
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_stop_on_http_rejection(self):
        getter = Mock(side_effect=subprocess.CalledProcessError(22, "curl"))
        with TemporaryDirectory() as tmp, patch.object(sectors, "doc_check"):
            with self.assertRaisesRegex(ValueError, "HTTP"):
                sectors.collect(FRI, root=Path(tmp), clock=lambda: SUN, getter=getter)
            self.assertEqual(getter.call_count, 1)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_archives_must_share_same_close(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            roots = [base / "broad", base / "industry", base / "other"]
            for root in roots:
                for d in [FRI, MON]:
                    (root / d).mkdir(parents=True)
                    if root == roots[-1] and d == MON:
                        continue
                    (root / d / "complete.json").write_bytes(b"{}")
            with (
                patch.object(report, "DATA", roots[0]),
                patch.object(sectors, "ROOT", roots[1]),
                patch.object(boards, "ROOT", roots[2]),
            ):
                self.assertEqual(report.common_day(clock=lambda: AT), FRI)
                (roots[2] / MON / "complete.json").write_bytes(b"{}")
                self.assertEqual(report.common_day(clock=lambda: AT), MON)
                self.assertEqual(report.common_day(clock=lambda: SUN), FRI)


class SimulateAppend(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.scope = {
            "H30164": sectors.ROWS["H30164"],
            "932077": sectors.ROWS["932077"],
        }
        for obj, k, val in (
            (sectors, "ROWS", self.scope),
            (sectors, "catalogue", Mock()),
            (sectors, "doc_check", Mock()),
            (sectors.time, "sleep", Mock()),
            (source, "sessions", lambda d: HISTORY + ([MON] if d == MON else [])),
        ):
            patcher = patch.object(obj, k, val)
            patcher.start()
            self.addCleanup(patcher.stop)

        def get(c, day, first):
            self.assertEqual(first, HISTORY[0])
            return mock_bytes(c, HISTORY, [82, 100, 101])

        sectors.collect(FRI, clock=lambda: SUN, getter=get, root=self.root)

    def append(self, prices=None):
        def get(c, day, first):
            self.assertEqual(first, "2026-12-24")
            return mock_bytes(c, [*HISTORY[1:], MON], prices or [100, 101, 99])

        return sectors.collect(MON, clock=lambda: AT, getter=get, root=self.root)

    def test_two_day_overlap(self):
        days, series = self.append()
        self.assertEqual(days, HISTORY + [MON])
        for values in series.values():
            self.assertEqual(values, [8200, 10000, 10100, 9900])
        self.assertEqual(
            sectors.load(MON, clock=lambda: AT, root=self.root), (days, series)
        )
        self.assertEqual(
            sectors.collect(
                MON,
                clock=lambda: AT,
                root=self.root,
                getter=lambda *_: self.fail("unexpected network"),
            ),
            (days, series),
        )

    def test_changed_prior_day(self):
        with self.assertRaisesRegex(ValueError, "修订"):
            self.append([100, 102, 99])
        self.assertFalse((self.root / MON / "complete.json").exists())
        days, _ = sectors.load(FRI, clock=lambda: AT, root=self.root)
        self.assertEqual(days, HISTORY)

    def test_tamper_detection(self):
        self.append()
        (self.root / FRI / "H30164.json").write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "校验"):
            sectors.load(MON, clock=lambda: AT, root=self.root)

    def test_partial_retry(self):
        def get(c, *_):
            if c == "932077":
                return b"[]"
            return mock_bytes(c, [*HISTORY[1:], MON], [100, 101, 99])

        with self.assertRaisesRegex(ValueError, "未通过"):
            sectors.collect(MON, clock=lambda: AT, getter=get, root=self.root)
        self.assertFalse((self.root / MON / "complete.json").is_file())
        self.assertEqual(self.append()[0][-1], MON)


@unittest.skipUnless((sectors.ROOT / FRI / "complete.json").is_file(), "需要原始归档")
class ObservedSectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = report.payload(FRI, clock=lambda: SUN)

    def test_industry_observations(self):
        state = {c: self.data["records"][c][-1] for c in sectors.ROWS}
        self.assertFalse(self.data["trade"])
        self.assertEqual(
            Counter(r["state"] for r in state.values()), {"bull": 10, "bear": 67}
        )
        key = [c for c, meta in sectors.ROWS.items() if meta["level"] == 1]
        self.assertEqual(
            {c for c in key if state[c]["state"] == "bull"}, {"932083", "932077"}
        )
        k = sorted(key, key=lambda c: state[c]["r20"])
        self.assertEqual((k[0], k[-1]), ("932085", "932081"))
        self.assertAlmostEqual(state[k[-1]]["r20"], 0.0319, places=4)

    def test_snapshot_coverage(self):
        values = list(
            csv.DictReader(
                io.StringIO(report.table(self.data, latest=True).decode("utf-8-sig"))
            )
        )
        self.assertEqual(len(values), 86)
        self.assertEqual({r["交易日"] for r in values}, {FRI})
        self.assertEqual({r["指数代码"] for r in values}, set(report.LABELS))
        self.assertEqual(
            next(r for r in values if r["指数代码"] == "932588")["来源说明"],
            "指标含发布前历史",
        )

    def test_only_known_rows_in_interactive_data(self):
        packed = report.for_view(self.data)
        for code, m in packed["matrix"].items():
            self.assertEqual(len(m), 723)
            for j, (close, tag, start, stamp, pivot, top, ma, peak) in enumerate(m):
                self.assertTrue(
                    all(x is None or 0 <= x <= j for x in (start, stamp, pivot, top))
                )
                src = self.data["records"][code][j]
                self.assertEqual(src["close"], close)
                self.assertEqual(
                    src["state"], {-1: "bear", 0: "waiting", 1: "bull"}[tag]
                )
                self.assertEqual(src["high244"], peak)
                self.assertEqual(src["ma200"], None if ma is None else ma / 200)
