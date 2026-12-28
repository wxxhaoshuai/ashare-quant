"""Verification must fail on missing export receipts, including concurrent loss."""

import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from alpha import cli, replay


class ManifestRequired(unittest.TestCase):
    def test_missing_receipt_stops_before_expensive_replay(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(cli, "OUT", Path(folder)),
            patch.object(replay, "execute") as runner,
        ):
            for action in ["verify", "audit"]:
                with (
                    self.subTest(action=action),
                    self.assertRaisesRegex(SystemExit, "导出清单"),
                ):
                    cli.command(Namespace(action=action))
            runner.assert_not_called()

    def test_receipt_also_checked_after_replay(self):
        with TemporaryDirectory() as folder:
            where = Path(folder)
            (where / "exports.json").write_text("{}")
            empty = where / "empty"
            with (
                patch.object(cli, "OUT", where),
                patch.object(
                    replay,
                    "execute",
                    side_effect=lambda **kw: (where / "exports.json").rename(empty),
                ),
                patch("alpha.run.status"),
                patch("alpha.shadow.DETAIL", where / "absent"),
                patch("alpha.report.verify") as verify,
                self.assertRaisesRegex(SystemExit, "期间导出清单缺失"),
            ):
                cli.command(Namespace(action="verify"))
            verify.assert_not_called()
