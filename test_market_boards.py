"""Local checks. Synthesize updates in temporary directories only."""

import json
import shutil
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from forward.clock_cn import parse
from market_cycle import boards, source

FRI = "2026-12-25"
MON = "2026-12-28"
SUN = parse("2026-12-27T22:30:00+08:00")
AFTER = parse("2026-12-28T16:00:00+08:00")
NAMES = {
    "000001": "上证指数",
    "399001": "深证成指",
    "399006": "创业板指",
    "000688": "科创50",
    "899050": "北证50",
}


def samples(c, ds, level=100):
    if c in boards.CNI:
        rows = [
            [d, level, level, level, level, level, 0, "0.00%", 0, 0, None]
            for d in reversed(ds)
        ]
        return {
            "code": 200,
            "total": len(ds),
            "data": {
                "indexName": NAMES[c],
                "indexCode": c,
                "item": boards.CNI_FIELDS[:],
                "data": rows,
            },
        }
    rows = [
        {
            "indexNameCn": NAMES[c],
            "indexCode": c,
            "tradeDate": d.replace("-", ""),
            "open": level,
            "close": level,
            "high": level,
            "low": level,
            "change": 0,
            "changePct": 0,
        }
        for d in ds
    ]
    return {"code": "200", "success": True, "data": rows}


def mock_getter(c, day):
    return json.dumps(samples(c, source.sessions(day))).encode()


class BoardParsing(unittest.TestCase):
    def test_round_after_check(self):
        days = [FRI, MON]
        for level, expected in ((1234.565, 123457), (1234.5649, 123456)):
            for code in boards.CNI:
                self.assertEqual(
                    boards.decode(json.dumps(samples(code, days, level)), code, days),
                    [expected] * 2,
                )

    def test_malformed_cni(self):
        d = [FRI, MON]
        c = "399001"

        def mutate(k, v):
            payload = samples(c, d)
            payload["data"]["data"][0][k] = v
            return payload

        for problem in (
            None,
            [],
            samples("399006", d),
            samples(c, [FRI]),
            mutate(0, FRI),
            mutate(1, 99),
            mutate(2, 98),
            mutate(3, 105),
            mutate(4, 0),
            mutate(5, 100.00001),
            mutate(6, 0.001),
            mutate(6, False),
            mutate(7, "NaN%"),
            mutate(7, "4.00%"),
        ):
            with self.assertRaises(ValueError):
                boards.decode(json.dumps(problem), c, d)
        payload = samples(c, d)
        payload["data"]["item"][1] = "volume"
        with self.assertRaises(ValueError):
            boards.decode(json.dumps(payload), c, d)

    def test_malformed_csi(self):
        ds = [FRI, MON]
        for key, value in (
            ("changePct", 1),
            ("change", 1),
            ("indexCode", "000688"),
            ("indexNameCn", "创业板指"),
            ("tradeDate", "20261225"),
            ("high", 99),
            ("low", 101),
        ):
            r = samples("000001", ds)
            r["data"][-1][key] = value
            with self.assertRaises(ValueError):
                boards.decode(json.dumps(r), "000001", ds)

    def test_public_domains(self):
        self.assertEqual(boards.NAMES, NAMES)
        for c in NAMES:
            url = boards.url(c, FRI)
            self.assertTrue(
                url.startswith(
                    "https://www.cnindex.com.cn/"
                    if c in boards.CNI
                    else "https://www.csindex.com.cn/"
                )
            )
            self.assertIn("indexCode=" + c, url)
        with self.assertRaises(ValueError):
            boards.url("000300", FRI)


class BoardArchives(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.enterContext(patch("market_cycle.boards.time.sleep"))

    def populate(self):
        return boards.collect(
            FRI, root=self.folder, getter=mock_getter, clock=lambda: SUN
        )

    def test_resume_read_only_and_monday(self):
        ds, s = self.populate()
        self.assertEqual(ds, source.sessions(FRI))
        self.assertEqual(set(s), set(NAMES))
        forbidden = Mock(side_effect=AssertionError("意外请求"))
        self.assertEqual(
            boards.collect(FRI, root=self.folder, getter=forbidden, clock=lambda: SUN),
            (ds, s),
        )
        forbidden.assert_not_called()
        next_days, out = boards.collect(
            MON, root=self.folder, getter=mock_getter, clock=lambda: AFTER
        )
        self.assertEqual(next_days, ds + [MON])
        self.assertEqual(s, {code: out[code][:-1] for code in out})
        self.assertEqual(
            boards.load(FRI, root=self.folder, clock=lambda: AFTER), (ds, s)
        )
        self.assertEqual(
            len(boards.sources(MON, root=self.folder, clock=lambda: AFTER)), 5
        )

    def test_complete_prefix_adds_just_the_missing_day_and_keeps_receipts(self):
        self.populate()
        days = source.sessions(MON)

        def get(c, d):
            return mock_getter(c, FRI if c == "399006" else d)

        def near(c, d, *, first):
            self.assertEqual((c, d, first), ("399006", MON, days[-3]))
            return json.dumps(samples(c, days[-3:])).encode()

        extra = Mock(side_effect=near)
        observed, out = boards.collect(
            MON, root=self.folder, clock=lambda: AFTER, getter=get, tail_getter=extra
        )
        self.assertEqual(observed, days)
        self.assertEqual(out["399006"], [10000] * len(days))
        self.assertEqual(extra.call_count, 1)
        files = boards.sources(MON, root=self.folder, clock=lambda: AFTER)
        self.assertIn("startDate=" + days[-3], files["399006"]["supplement"]["source"])
        self.assertNotIn("supplement", files["399001"])
        tail = self.folder / MON / "399006.tail.json"
        original = tail.read_bytes()
        tail.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "指纹"):
            boards.load(MON, root=self.folder, clock=lambda: AFTER)
        tail.write_bytes(original)
        manifest = self.folder / MON / "complete.json"
        data = json.loads(manifest.read_bytes())
        data["sources"]["399006"]["supplement"]["received"] = (
            AFTER - timedelta(seconds=1)
        ).isoformat()
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "补充时间"):
            boards.sources(MON, root=self.folder, clock=lambda: AFTER)

    def test_overlap_must_agree_before_rounding_and_partial_tail_not_allowed(self):
        self.populate()
        ds = source.sessions(MON)

        def get(c, d):
            return mock_getter(c, FRI if c == "399006" else d)

        near = samples("399006", ds[-3:], 100.0001)
        for response in [
            near,
            samples("399006", ds[-3:-1]),
            samples("399001", ds[-3:]),
        ]:
            with self.assertRaises(ValueError):
                boards.collect(
                    MON,
                    root=self.folder,
                    clock=lambda: AFTER,
                    getter=get,
                    tail_getter=Mock(return_value=json.dumps(response).encode()),
                )
            self.assertFalse((self.folder / MON).exists())

    def test_never_supplement_invalid_prefix_or_rejected_requests(self):
        self.populate()
        ds = source.sessions(MON)
        for response in [
            samples("399006", ds[:-2]),
            samples("399006", ds[1:]),
            samples("399006", ds[:-1], 101),
            None,
        ]:

            def get(c, d, response=response):
                if c != "399006":
                    return mock_getter(c, d)
                if response is None:
                    raise ConnectionError("403")
                return json.dumps(response).encode()

            extra = Mock(side_effect=AssertionError("不应请求"))
            with self.assertRaises((ValueError, ConnectionError)):
                boards.collect(
                    MON,
                    root=self.folder,
                    clock=lambda: AFTER,
                    getter=get,
                    tail_getter=extra,
                )
            extra.assert_not_called()
            self.assertFalse((self.folder / MON).exists())

    def test_price_revision_blocks_publication(self):
        self.populate()
        with self.assertRaisesRegex(ValueError, "历史收盘发生修订"):
            boards.collect(
                MON,
                root=self.folder,
                clock=lambda: AFTER,
                getter=lambda c, d: json.dumps(
                    samples(c, source.sessions(d), 101)
                ).encode(),
            )
        self.assertFalse((self.folder / MON).exists())

    def test_interruption_no_partial_data(self):
        calls = []

        def fail(c, d):
            calls.append(c)
            if len(calls) == 2:
                raise ConnectionError("429")
            return mock_getter(c, d)

        with self.assertRaises(ConnectionError):
            boards.collect(FRI, clock=lambda: SUN, getter=fail, root=self.folder)
        self.assertEqual(len(calls), 2)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_clock_after_cutoff_and_clock_reversal(self):
        for seq in ([SUN, SUN, AFTER], [SUN, SUN, SUN, SUN - timedelta(seconds=1)]):
            with self.assertRaisesRegex(ValueError, "时钟或收盘日变化"):
                boards.collect(
                    FRI, root=self.folder, clock=iter(seq).__next__, getter=mock_getter
                )
            self.assertFalse((self.folder / FRI).exists())

    def test_wrong_day_no_requests(self):
        f = Mock()
        with self.assertRaises(ValueError):
            boards.collect(MON, clock=lambda: SUN, getter=f, root=self.folder)
        f.assert_not_called()

    def test_unavailable_yet_or_changed(self):
        self.populate()
        with self.assertRaisesRegex(ValueError, "时间记录"):
            boards.load(FRI, clock=lambda: SUN - timedelta(hours=1), root=self.folder)
        file = self.folder / FRI / "000688.json"
        file.write_bytes(file.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "指纹"):
            boards.sources(FRI, clock=lambda: AFTER, root=self.folder)

    @unittest.skipUnless(
        (boards.ROOT / FRI / "complete.json").is_file(), "需要五个原始指数归档"
    )
    def test_original_archive(self):
        shutil.copytree(boards.ROOT / FRI, self.folder / FRI)
        ds, s = boards.load(FRI, clock=lambda: SUN, root=self.folder)
        self.assertEqual(ds, source.sessions(FRI))
        self.assertEqual(len(ds), 723)
        self.assertEqual(
            {c: xs[-1] for c, xs in s.items()},
            {
                "000001": 355774,
                "399001": 1031005,
                "399006": 218933,
                "000688": 123462,
                "899050": 76851,
            },
        )
        for xs in s.values():
            self.assertEqual(len(xs), 723)
            self.assertTrue(all(type(v) is int and v > 0 for v in xs))
