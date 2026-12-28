"""Strict serialization and atomic writes for the paper exercise."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def atomic(path, content):
    atomic_chunks(
        path, (content if isinstance(content, bytes) else content.encode("utf-8"),)
    )


def atomic_chunks(path, chunks):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".forward-", delete=False) as tmp:
        try:
            for chunk in chunks:
                tmp.write(chunk)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def dump(path, value):
    atomic(path, encode(value) + b"\n")


def sealed(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".forward-") as tmp:
        tmp.write(encode(value) + b"\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            check(
                encode(read(path)) == encode(value), f"已有不同的封存记录 {path.name}"
            )
