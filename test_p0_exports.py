import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from alpha.common import write
from p0 import precision, publish


class Projection(unittest.TestCase):
    def test_content_and_list_required(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = {"test.md": b"abc"}
            meta = {"exports": {"test.md": "from-fresh-regeneration"}}
            with (
                patch.object(publish, "REPORTS", root),
                patch.object(publish, "EXPORTS", root / "manifest.json"),
            ):
                write(root / "test.md", b"abc")
                with self.assertRaises(ValueError):
                    publish._check(files, meta)
                write(root / "manifest.json", meta)
                self.assertEqual(publish._check(files, meta), 1)
                write(root / "test.md", b"abcd")
                with self.assertRaises(ValueError):
                    publish._check(files, meta)
                write(root / "manifest.json", {})
                with self.assertRaises(ValueError):
                    publish._check(files, meta)

    def test_html_data_is_not_executable(self):
        value = "</script><b>abc</b>"
        html = publish.page({"untrusted": value}).decode()
        self.assertNotIn(value, html)
        self.assertIn("\\u003c/script\\u003e", html)

    def test_rank_tie_order_code_first(self):
        x = pd.DataFrame(
            {"signal": ["1"] * 3, "code": ["C", "A", "B"], "n": [2.0, 2.0, 1.0]}
        )
        y = x.copy()
        y.loc[0, "n"] += 0.1
        delta = precision.changed(x, y, {"b_quiet": "n"})
        self.assertEqual(
            (delta["ranks"], delta["changed"], delta["stock_weeks"]), (2, 1, 2)
        )
        self.assertEqual(
            precision.changed(x, x.iloc[::-1], {"b_quiet": "n"})["changed"], 0
        )
        with self.assertRaises(ValueError):
            precision.changed(x, y, {"w_flow": "n"})
        with self.assertRaises(ValueError):
            precision.changed(x, pd.concat([x, x]), {"b_quiet": "n"})
        y.loc[0, "n"] = float("nan")
        with self.assertRaises(ValueError):
            precision.changed(x, y, {"b_quiet": "n"})

    def test_high_return_and_increment_are_distinct(self):
        checks = {"b_quiet": {"positive_years": 3, "winning_years": 4}}
        accounts = [
            {
                "factor": k,
                "sample": e,
                "scenario": m,
                "vs_price": 0 if k == "price" else (-0.01 if m == "double" else 0.01),
                "net_fen": 1,
            }
            for k in ("price", "b_quiet")
            for m in publish.MODES
            for e in publish.DATES
        ]
        windows = [
            {
                "factor": "b_quiet",
                "sample": "validation",
                "scenario": m,
                "key": i,
                "total": 0.31,
                "hit": False,
                "doubled": False,
            }
            for m in publish.MODES
            for i in range(13)
        ]
        diagnostic = [
            {
                "factor": "b_quiet",
                "sample": e,
                "after_drop": 0.01,
                "edge_after_drop": -0.01,
            }
            for e in publish.DATES
        ]
        counts = publish._counts(checks, accounts, windows, diagnostic)
        self.assertEqual(counts["double_profitable"], ["b_quiet"])
        self.assertEqual(counts["double_ahead"], [])
        self.assertEqual(counts["positive_years"], [])
        self.assertEqual(counts["winning_years"], ["b_quiet"])
        self.assertFalse(counts["edge_after_drop"])
        with self.assertRaises(ValueError):
            publish._counts(checks, accounts, windows[1:], diagnostic)


if __name__ == "__main__":
    unittest.main()
