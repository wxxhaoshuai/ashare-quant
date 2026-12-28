"""Two public quote feeds, no network in tests. Exercise real close and malformed packets."""

import json
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from forward import quotes

_SAMPLE = Path(__file__).parent / "forward" / "fixtures" / "quotes-20261225.json"
_RECORD = json.loads(_SAMPLE.read_text(encoding="utf-8"))
_CODES = _RECORD["codes"]


def _row(code, provider="tencent", changes=None):
    text = _RECORD[provider]["rows"][_CODES.index(code)]
    if changes:
        head, fields, end = text.split('"')
        sep = "~" if provider == "tencent" else ","
        parts = fields.split(sep)
        for index, value in changes.items():
            parts[index] = value
        text = head + '"' + sep.join(parts) + '"' + end
    return text.encode("gb18030")


class QuoteParsing(TestCase):
    def test_real_closing_samples(self):
        samples = {}
        for provider in ("tencent", "sina"):
            rows = b"\n".join(_row(code, provider) for code in _CODES)
            samples[provider], errors = quotes.parse(rows, _CODES, provider)
            self.assertEqual(errors, [])
        for code in _CODES:
            a, b = (samples[k][code] for k in ("tencent", "sina"))
            self.assertEqual((a.source, b.source), ("tencent", "sina"))
            self.assertFalse(a.limit_estimated)
            self.assertEqual(b.limit_estimated, code != quotes.INDEX)
            for field in (
                "last",
                "prev",
                "open",
                "high",
                "low",
                "bid",
                "ask",
                "upper",
                "lower",
            ):
                self.assertEqual(getattr(a, field), getattr(b, field), (code, field))
            self.assertLessEqual(abs(a.amount - b.amount), 1)
            self.assertLessEqual(abs(a.volume - b.volume), 50)
            for attr in ("bid_size", "ask_size"):
                self.assertLessEqual(getattr(a, attr), getattr(b, attr))
                self.assertLessEqual(getattr(b, attr) - getattr(a, attr), 100)
        tx = samples["tencent"]
        self.assertEqual(tx["sz.000001"].stamp, "2026-12-25T16:15:00+08:00")
        self.assertEqual(tx["sz.000001"].volume, 80_092_500)
        self.assertEqual(tx["sh.688981"].volume, 34_668_432)
        self.assertEqual(tx["sh.688981"].amount, 3_960_780_633)
        self.assertEqual(tx["sh.600519"].upper, 167943)
        self.assertEqual(tx["sh.600519"].lower, 137408)
        self.assertEqual(tx["sz.302132"].last, 5410)
        self.assertEqual(tx["sh.688506"].ask_size, 0)
        self.assertEqual(samples["sina"]["sh.688506"].ask_size, 44)
        lock = tx["sh.603893"]
        self.assertEqual(
            (lock.last, lock.lower, lock.bid_size, lock.bid), (21321, 21321, 0, 0)
        )
        for group in samples.values():
            index = group[quotes.INDEX]
            self.assertEqual(index.last, 390284)
            self.assertEqual(
                (index.upper, index.lower, index.ask, index.bid), (0, 0, 0, 0)
            )

    def test_malformed_row_does_not_poison_other_securities(self):
        good = "sh.600519"
        bad = "sz.000001"
        for provider, mutations in (
            (
                "tencent",
                [
                    {2: "003333"},
                    {0: "1"},
                    {61: "GP-A-KCB"},
                    {4: "NaN"},
                    {6: "Infinity"},
                    {1: "*ST测试"},
                    {1: "N测试"},
                    {1: "<script>"},
                    {3: "12.068"},
                    {9: "12.06"},
                    {20: "-1"},
                    {30: "20261225169999"},
                    {35: "12.06/90000/2"},
                    {57: "0"},
                    {47: "13"},
                    {6: "802", 36: "802", 35: ""},
                    {33: "12.04"},
                    {48: "-1"},
                ],
            ),
            (
                "sina",
                [
                    {8: "1.5"},
                    {31: "9:30:12"},
                    {32: "01"},
                    {2: "0"},
                    {21: "12.07"},
                    {1: "410.000"},
                    {6: "12.06", 11: "12.06"},
                    {10: "1e9"},
                    {9: "-1"},
                    {5: "0"},
                ],
            ),
        ):
            for change in mutations:
                with self.subTest(source=provider, change=change):
                    payload = _row(good, provider) + _row(bad, provider, change)
                    rows, issues = quotes.parse(payload, [bad, good], provider)
                    self.assertEqual(list(rows), [good])
                    self.assertTrue(issues)
                    self.assertIn(bad, issues[0])

    def test_missing_price_and_zero_book_are_not_tradable(self):
        code = "sh.600519"
        for change in [{19: "", 20: ""}, {19: "0", 20: "0"}]:
            rows, errors = quotes.parse(_row(code, changes=change), [code])
            self.assertEqual(errors, [])
            self.assertEqual((rows[code].ask, rows[code].ask_size), (0, 0))
        suspect = _row(code, changes={19: "0", 20: "3"})
        rows, errors = quotes.parse(suspect, [code])
        self.assertEqual(rows, {})
        self.assertTrue(errors)

    def test_duplicate_missing_and_unrequested_records(self):
        a, b = "sz.000001", "sh.600519"
        payload = _row(a) + _row(b) + _row(a, changes={3: "bad"})
        rows, errors = quotes.parse(payload, [a, b])
        self.assertEqual(list(rows), [b])
        self.assertIn("重复", errors[0])
        rows, errors = quotes.parse(_row(b) + _row("sz.300750"), [a, b])
        self.assertEqual(list(rows), [b])
        self.assertEqual(len(errors), 2)

    def test_truncated_and_invalid_responses(self):
        k = "sh.600519"
        for packet in [
            b"",
            b'v_sh600519="bad";',
            _row(k)[:-1],
            b"redirect",
            b"<html>403</html>;",
            b"x" * (quotes.MAX_BYTES + 1),
            _row(k).replace("贵州".encode("gb18030"), b"\xff"),
        ]:
            rows, issues = quotes.parse(packet, [k])
            self.assertEqual(rows, {})
            self.assertTrue(issues)


class QuoteTransport(TestCase):
    def test_sends_only_whitelisted_symbols_and_providers(self):
        with patch.object(quotes, "urlopen") as network:
            for symbols in [
                ["sh600519"],
                ["sh.000001"],
                ["sh.510300"],
                ["sz.000001", "sz.000001"],
                ["sz.000001?key="],
                ["sz.000001\n"],
                [None],
                "sh.600519",
            ]:
                with self.assertRaises((TypeError, ValueError)):
                    quotes.fetch(symbols)
            for timeout in [True, float("nan"), float("inf"), -1, 0, 31]:
                with self.assertRaises(ValueError):
                    quotes.fetch(_CODES, timeout)
            with self.assertRaises(ValueError):
                quotes.fetch(_CODES, provider="https://unknown")
            self.assertEqual(quotes.fetch([]), ({}, []))
            network.assert_not_called()

    def test_batches_without_turning_errors_into_stale_quotes(self):
        # Generate 101 distinct request symbols. No real HTTP traffic.
        symbols = [f"sh.600{i:03}" for i in range(101)]

        def replies(batch, timeout, provider):
            if batch[0] == symbols[0]:
                raise URLError("private proxy detail")
            return b"\n".join(
                _row("sh.600519").replace(b"600519", key[3:].encode()) for key in batch
            )

        with patch.object(quotes, "_download", side_effect=replies) as transport:
            rows, errors = quotes.fetch(symbols)
            self.assertEqual(transport.call_count, 2)
            self.assertNotIn("private", str(errors))
            self.assertEqual(list(rows), symbols[quotes.BATCH :])
            self.assertTrue(errors)
        with patch.object(quotes, "_download", side_effect=TimeoutError):
            rows, errors = quotes.fetch(symbols)
            self.assertFalse(rows)
            self.assertTrue(errors)

    def test_rate_limit_stops_no_fallback_or_retry(self):
        for status in (401, 403, 429):
            refused = HTTPError("bad", status, "closed", None, None)
            with patch.object(quotes, "_download", side_effect=refused) as network:
                rows, errors = quotes.fetch([f"sh.600{i:03}" for i in range(101)])
                self.assertFalse(rows)
                self.assertIn(str(status), errors[0])
                self.assertEqual(network.call_count, 1)

    def test_sina_and_tencent_request_allowlist(self):
        for src, url in [
            ("tencent", "https://qt.gtimg.cn/q="),
            ("sina", "https://hq.sinajs.cn/list="),
        ]:
            with patch.object(quotes, "urlopen") as send:
                response = send.return_value.__enter__.return_value
                response.geturl.return_value = url + "sz000001,sh000300"
                response.status = 200
                response.read.return_value = _row("sh.000300", src) + _row(
                    "sz.000001", src
                )
                rows, errors = quotes.fetch(["sz.000001", "sh.000300"], provider=src)
                self.assertFalse(errors)
                self.assertEqual(list(rows), ["sz.000001", "sh.000300"])
                req = send.call_args.args[0]
                self.assertEqual(req.full_url, response.geturl.return_value)
                self.assertEqual(req.get_method(), "GET")
                self.assertFalse(req.has_header("Cookie"))
                self.assertFalse(req.has_header("Authorization"))
                self.assertTrue(0 < send.call_args.kwargs["timeout"] <= 4.0)
                response.read.assert_called_once_with(quotes.MAX_BYTES + 1)

    def test_timeout_covers_all_batches_and_discards_late_packets(self):
        gate = Lock()
        started = Event()
        finish = Event()
        a, b = "sh.600519", "sz.000001"

        def stall(batch, timeout, provider):
            if batch == [b]:
                started.set()
                finish.wait(3)
            return _row(batch[0], provider)

        with (
            patch.dict(quotes._INFLIGHT, {"tencent": gate}),
            patch.object(quotes, "BATCH", 1),
            patch.object(quotes, "_download", side_effect=stall) as transport,
        ):
            try:
                t0 = monotonic()
                rows, errors = quotes.fetch([a, b, "sh.600000"], timeout=0.15)
                elapsed = monotonic() - t0
                self.assertLess(elapsed, 1.2)
                self.assertTrue(started.is_set())
                self.assertEqual(list(rows), [a])
                self.assertIn("超时", errors[0])
                self.assertEqual(transport.call_count, 2)
                self.assertLess(
                    transport.call_args_list[1].args[1],
                    transport.call_args_list[0].args[1],
                )
                self.assertIn("尚未结束", quotes.fetch([a])[1][0])
                self.assertEqual(transport.call_count, 2)
                alternate, issues = quotes.fetch([a], provider="sina")
                self.assertEqual(issues, [])
                self.assertEqual(alternate[a].source, "sina")
            finally:
                finish.set()
                self.assertTrue(gate.acquire(timeout=1))
                gate.release()
            current, _ = quotes.fetch([a])
            self.assertEqual(list(current), [a])
            self.assertEqual(list(rows), [a])
