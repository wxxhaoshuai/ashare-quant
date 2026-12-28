"""I/O helpers. Immutable archives are versioned separately from the simulation."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def guard(ok, why):
    if not ok:
        raise ValueError(why)


def scalar(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def encode(obj):
    return json.dumps(
        obj,
        default=scalar,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value, sealed=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        value
        if isinstance(value, bytes)
        else value.encode()
        if isinstance(value, str)
        else encode(value) + b"\n"
    )
    with NamedTemporaryFile(dir=path.parent, delete=False, prefix=".alpha-") as handle:
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
            if not sealed:
                os.replace(handle.name, path)
            else:
                try:
                    os.link(handle.name, path)
                except FileExistsError:
                    guard(path.read_bytes() == content, "封存文件不同 " + path.name)
        finally:
            Path(handle.name).unlink(missing_ok=True)
