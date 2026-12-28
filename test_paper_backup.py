"""Only mocked services. No application lifecycle or account side effects."""

import io
import unittest
from contextlib import nullcontext, redirect_stdout
from unittest.mock import Mock, patch

import paper_backup as backup
from alpha import safeguard


class Recovery(unittest.TestCase):
    def test_live_instance_is_unchanged(self):
        with (
            patch.object(backup.server, "running", return_value=True),
            patch.object(backup, "Journal") as db,
            patch.object(backup.server, "open_view") as view,
            redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(backup.serve(show=True))
            db.assert_not_called()
            view.assert_called_once_with(backup.server.BASE_URL)

    def test_only_sealed_paper_mode(self):
        state = {
            "policy": {"paper_only": True},
            "signal": safeguard.SIGNAL,
            "session": safeguard.SESSION,
            "key": safeguard.KEY,
            "paused": True,
            "holds": [],
            "books": {
                k: {"orders": [0] * n, "breached": False}
                for k, n in safeguard.COUNTS.items()
            },
        }
        conn = Mock()
        conn.execute.return_value.fetchone.return_value = ("install", safeguard.INITIAL)
        view = Mock()
        view.reader.return_value = nullcontext(conn)
        view.state.return_value = state
        db = Mock()
        db.snapshot.return_value = nullcontext(view)
        with patch.object(safeguard, "verify_inputs"), redirect_stdout(io.StringIO()):
            backup.check_plan(db)
            self.assertTrue(state["paused"])
            for variant in (
                dict(state, policy={"paper_only": False}),
                dict(state, key="changed"),
                dict(state, books={}),
            ):
                view.state.return_value = variant
                with self.assertRaises(ValueError):
                    backup.check_plan(db)

    def test_lock_failure_never_attempts_new_engine(self):
        with (
            patch.object(backup.server, "running", return_value=False),
            patch.object(backup, "Journal"),
            patch.object(backup.server, "exclusive", side_effect=ValueError("locked")),
            patch.object(backup, "CheckpointEngine") as engine,
        ):
            with self.assertRaises(ValueError):
                backup.serve()
            engine.assert_not_called()

    def test_releases_worker_on_exit(self):
        http = Mock()
        http.serve_forever.side_effect = KeyboardInterrupt()
        with (
            patch.object(backup.server, "running", return_value=False),
            patch.object(backup, "Journal") as db,
            patch.object(backup.server, "exclusive", return_value=nullcontext()),
            patch.object(backup, "CheckpointEngine") as engine,
            patch.object(backup.server, "LocalServer", return_value=nullcontext(http)),
            patch.object(backup, "check_plan") as verify,
            patch.object(backup.threading, "Thread") as thread,
            redirect_stdout(io.StringIO()),
        ):
            self.assertTrue(backup.serve())
            verify.assert_called_once_with(db.return_value)
            engine.assert_called_once_with(db.return_value)
            engine.return_value.start.assert_called_once()
            engine.return_value.stop.set.assert_called_once()
            thread.return_value.join.assert_called_once()
            thread.return_value.start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
