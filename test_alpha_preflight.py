"""The opening check cannot alter power settings or switch simulated trading on."""

import io
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from alpha import preflight


class Preflight(unittest.TestCase):
    def test_battery_or_conflicting_data(self):
        for source in ("Battery Power", "AC Power", "UPS Power"):
            ok, msg = preflight.assess_power(
                f"Now drawing from '{source}'\n 72%; discharging; 9:01 remaining",
                " sleep 0",
            )
            self.assertFalse(ok)
            self.assertIn("72%", msg)

    def test_only_system_idle_setting(self):
        source = "Now drawing from 'AC Power'\n 80%; charging; 0:40 remaining"
        self.assertTrue(
            preflight.assess_power(
                source, " displaysleep 1\n sleep 0 (sleep prevented by powerd)"
            )[0]
        )
        for value in ("", "disksleep 0", "displaysleep 0\n sleep 3"):
            self.assertFalse(preflight.assess_power(source, value)[0])

    def test_timeout_does_not_skip_health(self):
        with (
            patch.object(preflight.sys, "platform", "darwin"),
            patch.object(
                preflight.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired("pmset", 4),
            ) as run,
            patch.object(preflight.safeguard, "show") as show,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(preflight.main(), 2)
            show.assert_called_once_with()
            self.assertEqual(run.call_args.args[0], ["/usr/bin/pmset", "-g", "batt"])

    def test_power_and_service_not_conflated(self):
        for power, err, status in [
            (True, None, 0),
            (False, None, 2),
            (True, SystemExit("过期"), 1),
            (False, ConnectionRefusedError(), 1),
        ]:
            with (
                patch.object(preflight, "power", return_value=(power, "test")),
                patch.object(preflight.safeguard, "show", side_effect=err),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(preflight.main(), status)
                self.assertEqual("服务检查未通过" in out.getvalue(), status == 1)
