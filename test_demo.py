"""Public sample reproducibility and accounting. No network or live account."""

import io
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import start
from demo.engine import HERE, javascript, plan_for, run
from forward.journal import LIVE_DB, Journal
from forward.util import read


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = Journal.__init__
        paths = []

        def isolated(journal, path=LIVE_DB, **kwargs):
            assert Path(path).resolve() != LIVE_DB.resolve()
            paths.append(Path(path))
            return original(journal, path, **kwargs)

        with (
            patch.object(Journal, "__init__", isolated),
            patch(
                "socket.socket.connect",
                side_effect=AssertionError("Unexpected network"),
            ),
        ):
            cls.data = run()
        cls.paths = paths

    def test_static_bundle_matches_disposable_journal(self):
        self.assertTrue(self.paths)
        self.assertTrue(all(not p.exists() for p in self.paths))
        self.assertTrue(self.data["synthetic"])
        self.assertEqual(javascript(self.data), (HERE / "replay.js").read_bytes())
        self.assertEqual(len(self.data["stocks"]), 36)
        self.assertEqual(len(self.data["frames"]), 105)
        self.assertEqual(len(self.data["trades"]), 119)

    def test_selection_does_not_read_future_prices(self):
        scene = read(HERE / "scenario.json")
        original = plan_for(scene)
        del scene["market_bps"]
        self.assertEqual(original, plan_for(scene))
        for account in self.data["accounts"].values():
            sectors = Counter(
                self.data["stocks"][c]["industry"] for c in account["targets"]
            )
            self.assertEqual(sum(sectors.values()), 20)
            self.assertLessEqual(max(sectors.values()), 4)
        self.assertEqual(
            self.data["accounts"]["defensive"]["cap"], self.data["capital"] * 49 // 100
        )

    def test_fills_and_overnight_unlock(self):
        frames = self.data["frames"]
        self.assertEqual(len({f["at"][:10] for f in frames}), 5)
        for arm, account in self.data["accounts"].items():
            trades = [t for t in self.data["trades"] if t["arm"] == arm]
            self.assertEqual({t["step"] for t in trades}, {1, 2})
            self.assertTrue(
                any(t["qty"] < account["targets"][t["code"]] for t in trades)
            )
            self.assertGreater(frames[20]["books"][arm]["locked"], 0)
            self.assertEqual(frames[21]["books"][arm]["locked"], 0)

    def test_cash_fees_and_marks_reconcile_at_every_frame(self):
        for arm in self.data["accounts"]:
            cash, fees, count = self.data["capital"], 0, 0
            position = Counter()
            for i, frame in enumerate(self.data["frames"]):
                for t in self.data["trades"]:
                    if t["step"] == i and t["arm"] == arm:
                        position[t["code"]] += t["qty"]
                        cash -= t["price"] * t["qty"] + t["fees"]
                        fees += t["fees"]
                        count += 1
                b = frame["books"][arm]
                market = sum(qty * frame["quotes"][c] for c, qty in position.items())
                self.assertGreaterEqual(cash, 0)
                self.assertEqual(
                    (b["cash"], b["fees"], b["fills"]), (cash, fees, count)
                )
                self.assertEqual((b["market"], b["equity"]), (market, market + cash))


class Launcher(unittest.TestCase):
    def test_no_python_packages_or_installer_needed_for_static_view(self):
        with (
            patch("sys.argv", ["start.py", "--bundled"]),
            patch(
                "start.subprocess.run",
                side_effect=AssertionError("Unexpected subprocess"),
            ),
            patch("start.webbrowser.open", return_value=True) as browser,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(start.main(), 0)
            browser.assert_called_once_with((HERE / "index.html").as_uri())

    def test_rebuild_failure_is_visible_to_automation(self):
        with (
            patch("sys.argv", ["start.py", "--no-open"]),
            patch("start.subprocess.run", side_effect=OSError()),
            patch("start.webbrowser.open") as browser,
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(start.main(), 1)
            browser.assert_not_called()

    def test_preexisting_folder_is_not_a_virtual_environment(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(start, "RESEARCH", Path(folder)),
            patch("start.subprocess.run") as command,
        ):
            with self.assertRaises(RuntimeError):
                start.install_research()
            command.assert_not_called()
