"""Bound work per PDF and catch broken cross-reference offsets before parsing the page tree."""

import re
import signal
import threading
from contextlib import contextmanager

import pdfplumber


class UnreadablePDF(ValueError):
    pass


def preflight(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        stream.seek(max(0, size - 4096))
        offsets = re.findall(rb"startxref\s+([0-9]{1,12})\s+%%EOF", stream.read())
        if not offsets or not 0 < int(offsets[-1]) < size:
            raise UnreadablePDF("PDF 索引位置无效")
        stream.seek(int(offsets[-1]))
        prefix = stream.read(48)
        if not re.match(rb"(?:xref\b|\d+\s+\d+\s+obj\b)", prefix):
            raise UnreadablePDF("PDF 交叉引用表偏移异常")


@contextmanager
def open_pdf(path, seconds=18):
    """The serial CLI on macOS can safely interrupt malformed documents. Leave host timers intact."""
    preflight(path)

    def stop(*_):
        raise UnreadablePDF("单份 PDF 解析超时")

    arm = (
        hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
        and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    )
    if arm:
        before = signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        with pdfplumber.open(path) as doc:
            yield doc
    finally:
        if arm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, before)
