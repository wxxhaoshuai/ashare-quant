"""Report generated only with fictional transactions in tests."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from alpha import safeguard
from forward.clock_cn import parse
from p0 import desk, supermind
from test_p0_reconcile import CANCEL, DAY, FILL, GROUPS, SECOND, csv_data, sample_data

TRADE = f"{DAY},price,true,099999.SZ,{DAY}T09:40:00,MX17,300,SIDE.BUY,10.019969,1.35,0.5,1.85"


def sm():
    return io.StringIO(supermind.HEADER + "\n" + TRADE + "\n")


class DeskTest(unittest.TestCase):
    def setUp(self):
        scope = patch.object(safeguard, "COUNTS", GROUPS)
        scope.start()
        self.addCleanup(scope.stop)
        self.data = sample_data()

    def test_no_file_initial(self):
        d = desk.project(self.data)
        self.assertEqual(d["groups"], list(GROUPS))
        self.assertEqual(d["books"]["price"]["quantity"], 300)
        self.assertNotIn("average", d["books"]["combined"]["rows"][0])
        for n, b in desk.templates():
            self.assertEqual(len(b.decode("utf-8-sig").splitlines()), 1)
            self.assertIn("template", n)

    def test_sides_aggregate_without_reapplying_costs(self):
        d = desk.project(self.data, source="supermind", arm="price", stream=sm())
        self.assertEqual(d["groups"], ["price"])
        line = d["books"]["price"]["rows"][0]
        self.assertEqual(line["average"], "10.019969")
        self.assertEqual(line["cost"], "1.85")
        self.assertEqual(line["problems"], [])
        self.assertNotIn("MX17", json.dumps(d))
        with self.assertRaises(ValueError):
            desk.project(
                self.data,
                source="supermind",
                arm="price",
                stream=sm(),
                cutoff=parse(DAY + "T09:35:00+08:00"),
            )

    def test_csv_cancels_and_discrepancy(self):
        totals = desk.project(
            self.data, source="app", arm="price", stream=csv_data(FILL, SECOND, CANCEL)
        )
        self.assertEqual(totals["books"]["price"]["problem_count"], 0)
        self.assertEqual(totals["books"]["price"]["rows"][0]["cancelled"], 1)
        totals = desk.project(
            self.data, source="app", arm="price", stream=csv_data(FILL)
        )
        self.assertEqual(totals["books"]["price"]["problem_count"], 1)
        with self.assertRaises(ValueError):
            desk.project(self.data, source="app", arm="combined", stream=csv_data(FILL))

    def test_reject_before_open_and_missing_source(self):
        with self.assertRaises(ValueError):
            desk.project(
                dict(self.data, before=True),
                source="app",
                arm="price",
                stream=csv_data(FILL),
            )
        with self.assertRaises(ValueError):
            desk.project(self.data, stream=sm())
        with self.assertRaises(ValueError):
            desk.project(
                self.data, source="supermind", arm="price", stream=csv_data(FILL)
            )

    def test_desk_does_not_leak_ids_or_replace(self):
        with (
            tempfile.TemporaryDirectory() as short,
            patch.object(desk.reconcile, "snapshot", return_value=self.data),
        ):
            folder = Path(short)
            f = folder / "source.csv"
            dest = folder / "out.html"
            f.write_text(csv_data(FILL, SECOND).getvalue(), encoding="utf-8-sig")
            original = f.read_bytes()
            path, payload = desk.build("app", "price", f, dest)
            self.assertEqual(payload["groups"], ["price"])
            html = path.read_text()
            self.assertNotIn("X1", html)
            self.assertNotIn(str(f), html)
            self.assertNotIn("/*PAYLOAD*/", html)
            with self.assertRaises(ValueError):
                desk.build("app", "price", f, dest)
            self.assertEqual(path.read_text(), html)
            self.assertEqual(f.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
