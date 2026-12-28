"""Opt-in, next-poll source preference for one verified benchmark fault.

This module neither starts a service nor changes an existing Engine. The original
poll owns all quote requests, validation, matching, persistence and retry timing.
"""

import sqlite3
import zlib

from forward import BENCH
from forward.journal import proof, unpack
from forward.watch import Engine

_FAULT = "指数前收与已核验收盘不一致"
_OTHER = {"tencent": "sina", "sina": "tencent"}


def _failed_source(journal, key, poll):
    """The primary may already have fallen back. Only trust the submitted quote."""
    with journal.snapshot() as view:
        state = view.state()
        if (
            state["key"] != key
            or state["benchmark_ok"] is not False
            or state["bad"].get(BENCH) != _FAULT
        ):
            return None
        with view.reader() as conn:
            event = conn.execute(
                "SELECT seq,stamp,kind,payload,prior,result,head "
                "FROM events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
    if not event:
        return None
    seq, stamp, kind, payload, prior, result, head = event
    if (
        kind != "sample"
        or stamp != state["last_sample"]
        or not poll["attempted"] <= stamp <= poll["beat"]
        or proof(seq, stamp, kind, payload, prior, result) != head
    ):
        return None
    quote = unpack(payload)["quotes"][BENCH]
    return quote["source"] if quote["code"] == BENCH else None


class CheckpointEngine(Engine):
    """Keep the original Engine intact, changing preference only after a rejected poll."""

    def step(self):
        rounds = self.health()["rounds"]
        delay = super().step()
        poll = self.health()
        if poll["rounds"] == rounds + 1 and poll["issue"] == _FAULT:
            try:
                failed = _failed_source(self.db, self.session, poll)
            except (
                OSError,
                sqlite3.Error,
                zlib.error,
                ValueError,
                KeyError,
                TypeError,
            ):
                # The poll was already committed. Never retry or change preference
                # on ambiguous evidence, including a read failure or control event.
                return delay
            if failed == self.preferred and failed in _OTHER:
                self.preferred = _OTHER[failed]
        return delay
