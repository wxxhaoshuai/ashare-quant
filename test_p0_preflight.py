"""Fabricated quotes, no socket, filesystem or account activity."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from alpha import safeguard
from forward import BENCH
from forward.clock_cn import parse
from forward.quotes import Quote
from p0 import preflight as pf

DAY = safeguard.SESSION
CODE = "sz.000002"
PLAN = {
    "session": DAY,
    "signal": safeguard.SIGNAL,
    "policy": {"paper_only": True},
    "details": {"index_close": 390000},
    "marks": {CODE: {"close": 2300}},
}
CLOCK = parse(DAY + "T09:20:30+08:00")


def sample(code, src, *, monday=False):
    price = pf.references(PLAN)[code]
    stamp = (DAY + "T09:20:00" if monday else safeguard.SIGNAL + "T15:00:00") + "+08:00"
    return Quote(
        code,
        "合成",
        stamp,
        0 if monday else price,
        price if monday else price - 3,
        0,
        0,
        0,
        0,
        0,
        0,
        src,
    )


class OpeningChecks(unittest.TestCase):
    def test_friday_and_monday_are_distinct(self):
        for mixed in (False, True):

            def fixture(symbols, timeout, provider, mixed=mixed):
                self.assertEqual(symbols, [BENCH, CODE])
                self.assertEqual(timeout, 4.0)
                return (
                    {
                        k: sample(k, provider, monday=mixed and provider == "sina")
                        for k in symbols
                    },
                    [],
                )

            result = pf.probe(PLAN, [BENCH], clock=lambda: CLOCK, get=fixture)
            self.assertEqual(result["both"], 2)
            self.assertEqual(result["friday_fields"], None if mixed else 2)
            self.assertEqual(result["providers"]["sina"]["monday"], 2 if mixed else 0)
            self.assertFalse(result["live_check"])

    def test_integrity(self):
        src = "tencent"
        q = sample(CODE, src, monday=True)
        for inp, expected in (
            (None, "missing"),
            (q, "monday"),
            (replace(q, prev=2301), "mismatch"),
            (replace(q, source="sina"), "missing"),
            (replace(q, code=BENCH), "missing"),
            (replace(q, stamp="2026-12-26T10:00:00+08:00"), "clock"),
            (replace(q, stamp=DAY + "T09:21:00+08:00"), "clock"),
            (replace(q, stamp=safeguard.SIGNAL + "T14:59:58+08:00"), "clock"),
            (replace(q, stamp=DAY + "T09:20:00"), "clock"),
            (replace(q, stamp=""), "clock"),
        ):
            with self.subTest(row=inp):
                self.assertEqual(pf.reference(inp, src, CODE, CLOCK, 2300), expected)
        idx = sample(BENCH, src, monday=True)
        self.assertEqual(pf.reference(idx, src, BENCH, CLOCK, 390001), "monday")
        self.assertEqual(pf.reference(idx, src, BENCH, CLOCK, 390002), "mismatch")

    def test_source_mismatch_is_visible(self):
        def get(codes, provider, timeout):
            data = {c: sample(c, provider, monday=True) for c in codes}
            if provider == "sina":
                data[BENCH] = replace(data[BENCH], prev=390010)
            else:
                data.pop(CODE)
            return data, ["synthetic"]

        r = pf.probe(PLAN, [CODE, BENCH], clock=lambda: CLOCK, get=get)
        self.assertEqual(
            (r["both"], r["either"], r["watch_both"], r["watch_either"]), (0, 2, 0, 2)
        )
        self.assertEqual(r["providers"]["sina"]["benchmark"], "mismatch")
        self.assertEqual(r["providers"]["tencent"]["issues"], {CODE: "missing"})

    def test_no_off_window_requests_or_unsupported_mode(self):
        get = Mock()
        for dt in [
            pf.OPEN,
            parse(DAY + "T09:29:50+08:00"),
            parse("2026-12-24T15:00:00+08:00"),
        ]:
            with self.assertRaises(ValueError):
                pf.probe(PLAN, [BENCH], clock=lambda dt=dt: dt, get=get)
        with self.assertRaises(ValueError):
            pf.probe(
                dict(PLAN, policy={"paper_only": False}),
                [BENCH],
                clock=lambda: CLOCK,
                get=get,
            )
        get.assert_not_called()

    def test_default_skips_quote_request(self):
        with (
            patch.object(pf.local_health, "main", return_value=0),
            patch.object(pf, "run") as run,
        ):
            self.assertEqual(pf.main(), 0)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
