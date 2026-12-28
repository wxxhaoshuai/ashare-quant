"""Local, verifiable snapshots. A fingerprint checks consistency, not external timestamping."""

from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import pandas as pd

from alpha import HERE, PLAN, ROOT
from alpha.common import digest, guard, read, sha, write


def clock():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def versions(scripts):
    modules = [HERE / (n + ".py") for n in scripts]
    modules.extend([PLAN, HERE / "paper_inputs.json"])
    return {
        "source": {str(f.relative_to(ROOT)): sha(f) for f in sorted(modules)},
        "packages": {n: version(n) for n in ("numpy", "scipy", "pandas", "pyarrow")},
    }


def table(path, frame, verify=False):
    if not verify:
        write(path, frame.to_parquet(index=False, compression="zstd"), sealed=True)
    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True), pd.read_parquet(path), check_exact=True
    )


def document(path, value, verify=False):
    if not verify:
        write(path, value, sealed=True)
    guard(
        digest(read(path)) == digest(value),
        "计算结果与封存版本不一致 " + str(path.name),
    )


def contents(root):
    return {
        str(p.relative_to(root)): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "complete.json" and p.name != ".DS_Store"
    }


def seal(root, sources):
    files = contents(root)
    guard(files, "不能封存空目录")
    write(
        root / "complete.json",
        {"files": files, "inputs": sources, "created": clock()},
        sealed=True,
    )


def confirm(root, sources):
    done = read(root / "complete.json")
    guard(done["files"] == contents(root), "封存结果有增删或内容变化 " + root.name)
    guard(done["inputs"] == sources, "档案依赖或计算实现变化 " + root.name)
    return done


@contextmanager
def publish(root):
    root = Path(root)
    guard(not root.exists(), "已有同版本，拒绝覆盖 " + root.name)
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".alpha-build-", dir=root.parent) as scratch:
        ready = Path(scratch) / "bundle"
        ready.mkdir()
        yield ready
        guard((ready / "complete.json").is_file(), "未完成校验不能发布")
        ready.rename(root)
