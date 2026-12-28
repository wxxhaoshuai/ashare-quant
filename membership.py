"""Replay one verified index change at its first effective trading session."""

from dataclasses import dataclass
from datetime import date
import re
from typing import Iterable


def _unique_codes(codes: Iterable[str]) -> frozenset[str]:
    codes = tuple(codes)
    unique = frozenset(codes)
    if len(unique) != len(codes) or any(
        not re.fullmatch(r"(sh|sz)\.\d{6}", code) for code in unique
    ):
        raise ValueError("invalid or duplicated security identifier")
    return unique


@dataclass(frozen=True)
class MembershipReplay:
    base_session: date
    effective_session: date
    published_on: date
    before: frozenset[str]
    after: frozenset[str]

    @classmethod
    def from_change(
        cls,
        *,
        base_session: date,
        effective_session: date,
        published_on: date,
        base: Iterable[str],
        added: Iterable[str],
        removed: Iterable[str],
    ) -> "MembershipReplay":
        if base_session >= effective_session or published_on > effective_session:
            raise ValueError("invalid announcement or session dates")
        before = _unique_codes(base)
        incoming = _unique_codes(added)
        outgoing = _unique_codes(removed)
        if len(before) != 300 or not incoming or len(incoming) != len(outgoing):
            raise ValueError("expected 300 base members and an equal number of replacements")
        if incoming & before or not outgoing <= before:
            raise ValueError("change disagrees with the base membership")
        return cls(
            base_session, effective_session, published_on, before, (before - outgoing) | incoming
        )

    def for_session(self, session: date, *, known_by: date) -> frozenset[str]:
        """Use session-date membership given information known on the signal date."""
        if not self.base_session <= known_by <= session:
            raise ValueError("signal date is outside the replay interval")
        if session == self.base_session:
            return self.before
        if session != self.effective_session:
            raise ValueError("no verified snapshot for the requested session")
        # A publication date without a timestamp cannot prove intraday availability.
        if known_by <= self.published_on:
            raise ValueError("publication time is unverified at the signal cutoff")
        return self.after
