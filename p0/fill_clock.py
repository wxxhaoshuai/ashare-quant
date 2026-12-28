"""Compare the exact local fill window with all reported external increments."""

import re
from dataclasses import dataclass
from datetime import datetime

from alpha import safeguard
from alpha.common import guard
from forward.clock_cn import CN, local

START = "09:30:00"
STOP = "10:00:00"


def timestamp(stamp, line, cutoff=None):
    error = line + "须填本期的北京时间，精确到秒"
    guard(
        stamp[:10] == safeguard.SESSION
        and re.fullmatch(
            r"[T ][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:\+08:00)?",
            stamp[10:],
        ),
        error,
    )
    try:
        at = datetime.fromisoformat(stamp).replace(tzinfo=CN)
    except ValueError:
        raise ValueError(error) from None
    if cutoff is not None:
        guard(at <= local(cutoff), line + "成交或撤单时间晚于本机快照")
    return at


def bucket(at):
    time = local(at).strftime("%H:%M:%S")
    return "early" if time < START else "window" if time < STOP else "late"


@dataclass
class Split:
    early: int = 0
    window: int = 0
    late: int = 0

    def add(self, at, n):
        k = bucket(at)
        setattr(self, k, getattr(self, k) + n)

    def audit(self, total, local_qty):
        guard(self.early + self.window + self.late == total, "窗口内外累计股数对不上")
        notes = []
        if self.early:
            notes.append("09:30 前有成交")
        if self.late:
            notes.append("10:00 起有成交")
        if (self.early or self.late) and self.window != local_qty:
            notes.append("同窗股数不同")
        return notes
