"""Windows adapters used only by the exported copy. No change to any quote or trade rule."""

import errno
import os
import socket
import sys
import tempfile
import threading
from pathlib import Path


class WindowsLock:
    LOCK_EX, LOCK_NB, LOCK_UN = 2, 4, 8

    @classmethod
    def flock(cls, file, operation):
        import msvcrt

        fd = file if isinstance(file, int) else file.fileno()
        if operation not in (cls.LOCK_EX | cls.LOCK_NB, cls.LOCK_UN):
            raise ValueError("只支持非阻塞独占锁")
        op = msvcrt.LK_UNLCK if operation == cls.LOCK_UN else msvcrt.LK_NBLCK
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, op, 1)
            except OSError as exc:
                if operation != cls.LOCK_UN and exc.errno in (
                    errno.EACCES,
                    errno.EAGAIN,
                    errno.EDEADLK,
                ):
                    raise BlockingIOError("本地模拟账本已由其他窗口打开") from exc
                raise
        finally:
            os.lseek(fd, pos, os.SEEK_SET)


def publish(path, chunks, *, sealed=False, collision="文件已封存", as_json=False):
    """Close the staged file BEFORE linking or replacing it on NTFS."""
    from forward.util import check, encode, read

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".aq-")
    try:
        with os.fdopen(fd, "wb") as f:
            for chunk in chunks:
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        if sealed:
            try:
                os.link(name, path)
            except FileExistsError:
                if as_json:
                    identical = encode(read(path)) == encode(read(name))
                else:
                    identical = path.read_bytes() == Path(name).read_bytes()
                check(identical, collision + " " + path.name)
        else:
            os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def preserve(path, value):
    from forward.util import encode

    publish(
        path,
        [encode(value) + b"\n"],
        sealed=True,
        collision="已有不同的封存记录",
        as_json=True,
    )


def write(path, value, sealed=False):
    from alpha.common import encode

    content = (
        value
        if isinstance(value, bytes)
        else value.encode()
        if isinstance(value, str)
        else encode(value) + b"\n"
    )
    publish(path, [content], sealed=sealed, collision="封存文件不同")


class PublicDataDeadline:
    """Apply deadlines only to the single serial public BaoStock socket in a CLI child."""

    SIGALRM = 14

    def __init__(self):
        self.timer = None
        self.handler = None
        self.timed_out = False
        self.lock = threading.Lock()

    def getsignal(self, signum):
        return self.handler

    def signal(self, signum, handler):
        old, self.handler = self.handler, handler
        return old

    def alarm(self, seconds):
        from baostock.common import context

        with self.lock:
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            expired, self.timed_out = self.timed_out, False
            if expired:
                raise TimeoutError("公开行情读取超时")
            if not seconds:
                return

            def stop():
                with self.lock:
                    if self.timer is not timer:
                        return
                    self.timed_out = True
                    sock = getattr(context, "default_socket", None)
                    if sock:
                        try:
                            sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        sock.close()

            timer = threading.Timer(seconds, stop)
            timer.daemon = True
            self.timer = timer
            timer.start()


def canonical(mapping):
    result = {k.replace("\\", "/"): v for k, v in mapping.items()}
    if len(result) != len(mapping):
        raise ValueError("重复的路径")
    return result


def install(*, scoring=False):
    # The sealed algorithms and original input files stay byte-for-byte unchanged.
    if os.name == "nt":
        sys.modules["fcntl"] = WindowsLock
    from forward import util

    util.atomic_chunks = publish
    util.sealed = preserve
    from alpha import common

    common.write = write
    from alpha import safeguard

    original = safeguard.fingerprints
    safeguard.fingerprints = lambda: canonical(original())
    import ingest
    from forward import daily

    if os.name == "nt":
        daily.signal = ingest.signal = PublicDataDeadline()
    if not scoring:
        return
    from flow import archive, margin

    fingerprint = archive.fingerprints
    archive.fingerprints = lambda paths: canonical(fingerprint(paths))
    compute = margin.metadata

    def portable_metadata(*args, **kwargs):
        result = compute(*args, **kwargs)
        result["inputs"] = canonical(result["inputs"])
        return result

    margin.metadata = portable_metadata
    if os.name == "nt":
        # The built-in curl must be able to reopen this one temporary file.
        from functools import partial
        from types import SimpleNamespace

        import fetch_notices

        fetch_notices.tempfile = SimpleNamespace(
            NamedTemporaryFile=partial(
                tempfile.NamedTemporaryFile, delete_on_close=False
            )
        )
