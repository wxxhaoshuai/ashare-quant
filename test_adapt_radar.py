"""Synthetic quote timing only. No public request, ledger writes or order attempts."""

import unittest
from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock, patch

from adapt import radar
from forward import BENCH
from forward.clock_cn import iso, parse
from forward.quotes import Quote

AT = parse("2026-12-28T09:32:05+08:00")


def snapshot():
    names = tuple(f"sh.{600000 + i}" for i in range(300))
    prior = {k: 1000 for k in names}
    row = {
        "state": "mixed",
        "change": 0.0,
        "drop": 0.0,
        "gap": 0.0,
        "vol": 0.0,
        "breadth": 0.0,
        "above": 0,
        "eligible": 300,
    }
    base = radar.Basis(
        "2026-12-25",
        "test",
        names,
        prior,
        {k: v * 59.0 for k, v in prior.items()},
        (400_000,) * 120,
        row,
    )
    result = {}
    for source in radar.SOURCES:

        def q(code, last, src=source):
            index = code == BENCH
            return Quote(
                code,
                "样本",
                iso(AT),
                last,
                400_000 if index else 1000,
                0,
                0,
                1400,
                120000,
                0 if index else 1100,
                0 if index else 900,
                src,
            )

        result[source] = {
            BENCH: q(BENCH, 401000),
            **{c: q(c, 1001 if i < 180 else 999) for i, c in enumerate(names)},
        }
    return base, result


class TestRadar(unittest.TestCase):
    def setUp(self):
        self.b, self.q = snapshot()

    def run_radar(self):
        return radar.infer(self.b, self.q, AT)

    def change(self, code, **changes):
        row = self.q["sina"][code]
        self.q["sina"][code] = replace(row, **changes)

    def test_breadth_interval_near_boundary(self):
        self.assertEqual(self.run_radar()["state"], "rise")
        self.change(self.b.universe[1], last=999)
        r = self.run_radar()
        self.assertEqual(r["status"], "uncertain")
        self.assertEqual(r["possibilities"], ["mixed", "rise"])
        self.assertEqual(r["seen"], 299)
        self.assertIsNone(r["state"])
        self.assertFalse(r["trade"])

    def test_ex_divergence_or_stale_matches_count_as_unknown(self):
        for i in range(30):
            self.change(self.b.universe[-i - 1], prev=998)
        r = self.run_radar()
        self.assertEqual(r["seen"], 270)
        self.assertEqual(r["status"], "preview")
        self.change(self.b.universe[-31], stamp=iso(AT - timedelta(seconds=13)))
        self.assertEqual(self.run_radar()["status"], "uncertain")

    def test_benchmark_uncertain(self):
        for q in (
            {"source": "tencent"},
            {"stamp": iso(AT - timedelta(seconds=27))},
            {"last": 404000},
            {"prev": 399998},
            {"volume": 0},
        ):
            with self.subTest(changes=q):
                self.b, self.q = snapshot()
                self.change(BENCH, **q)
                self.assertIsNone(self.run_radar()["state"])

    def test_no_mixing_between_sessions(self):
        with self.assertRaises(ValueError):
            radar.infer(self.b, self.q, AT.replace(hour=11, minute=30))
        with self.assertRaises(ValueError):
            radar.infer(self.b, self.q, AT + timedelta(days=1))

    def test_unavailable_gaps_and_closing_time(self):
        get = Mock(side_effect=AssertionError("should not fetch"))
        with (
            patch.object(radar, "base", return_value=self.b),
            patch.object(radar, "most_recent", return_value=self.b.day),
        ):
            for dt in (
                AT - timedelta(days=1),
                AT.replace(hour=9, minute=29),
                AT.replace(hour=12),
                AT.replace(hour=14, minute=57),
                AT + timedelta(days=1),
            ):
                a = radar.read_once(request=True, clock=lambda time=dt: time, get=get)
                self.assertIsNone(a["intraday"])
            self.assertIsNone(radar.read_once(clock=lambda: AT, get=get)["intraday"])
        get.assert_not_called()

    def test_two_sources_query_all_symbols_once(self):
        calls = {s: [] for s in radar.SOURCES}

        def get(symbols, timeout, provider):
            self.assertLessEqual(len(symbols), radar.quotes.BATCH)
            self.assertTrue(0 < timeout <= 4)
            calls[provider].extend(symbols)
            return {k: self.q[provider][k] for k in symbols}, []

        with (
            patch.object(radar, "base", return_value=self.b),
            patch.object(radar, "most_recent", return_value=self.b.day),
        ):
            r = radar.read_once(request=True, clock=lambda: AT, get=get)
        for batch in calls.values():
            self.assertEqual(batch, [BENCH, *self.b.universe])
        self.assertEqual(r["intraday"]["state"], "rise")
        self.assertFalse(r["trade"])

    def test_no_reversal_or_session_escape(self):
        for deltas, calls in [
            ([0, -1], 0),
            ([0, 1, 2, 1, 1], 1),
            ([0, 1, 2, 3, 2], 1),
            ([0, 0, 0, 3 * 3600], 1),
            ([0, 0, 0, 0, 5 * 3600], 1),
        ]:
            times = [AT + timedelta(seconds=i) for i in deltas]
            with (
                patch.object(radar, "base", return_value=self.b),
                patch.object(radar, "most_recent", return_value=self.b.day),
            ):
                get = Mock(return_value=({}, []))
                result = radar.read_once(
                    request=True, clock=Mock(side_effect=times), get=get
                )
                self.assertIsNone(result["intraday"])
                self.assertEqual(get.call_count, calls)
                self.assertIn("时", result["reason"])

    def test_request_budget_and_throttle(self):
        for dt, calls in [
            (AT.replace(hour=11, minute=29, second=59, microsecond=990000), 0),
            (AT, 1),
        ]:
            with (
                patch.object(radar, "base", return_value=self.b),
                patch.object(radar, "most_recent", return_value=self.b.day),
            ):
                get = Mock(return_value=({}, ["tencent 第 1 批 HTTP 429"]))
                result = radar.read_once(request=True, clock=lambda d=dt: d, get=get)
                self.assertIsNone(result["intraday"])
                self.assertEqual(get.call_count, calls)

    def test_both_continuous_session_endpoints(self):
        for hour, minute in [(11, 30), (14, 57)]:
            later = AT.replace(hour=hour, minute=minute, second=0)
            begin = later - timedelta(seconds=2)
            for clocks in ([begin] * 3 + [later], [begin] * 4 + [later]):
                with (
                    patch.object(radar, "base", return_value=self.b),
                    patch.object(radar, "most_recent", return_value=self.b.day),
                ):
                    get = Mock(return_value=({}, []))
                    result = radar.read_once(
                        request=True, clock=Mock(side_effect=clocks), get=get
                    )
                    self.assertIsNone(result["intraday"])
                    self.assertEqual(get.call_count, 1)
                    self.assertLess(get.call_args.kwargs["timeout"], 2)

    def test_threshold_discontinuity_and_rolloff(self):
        # Oldest of 60 closes drops out for the next session.
        self.assertEqual(
            radar.boundary([400000] * 60 + [480000] + [420000] * 59), 378001
        )
        old = [390000] * 61 + [435762] + [390284] * 58
        cutoff = radar.boundary(old)
        self.assertEqual(cutoff, 392186)
        conf = radar.read(radar.RULES)["rules"]
        self.assertLess(radar.after_index(old, cutoff, conf)["drop"], 0.1)
        self.assertGreaterEqual(radar.after_index(old, cutoff - 1, conf)["drop"], 0.1)

    def test_index_on_both_sides_of_threshold(self):
        # Dual observations differ by just one tick. Ignoring one feed would classify.
        self.b = replace(self.b, index=(400000,) * 119 + (360000,))
        for name in radar.SOURCES:
            self.q[name][BENCH] = replace(
                self.q[name][BENCH], prev=360000, last=360000 + int(name == "tencent")
            )
        self.b = replace(self.b, index=(400000,) * 90 + (360000,) * 30)
        r = self.run_radar()
        self.assertEqual(r["status"], "uncertain")
        self.assertIn("stress", r["possibilities"])
        self.assertIn("repair", r["possibilities"])


if __name__ == "__main__":
    unittest.main()
