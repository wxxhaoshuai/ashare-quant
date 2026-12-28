"""Read a sealed campaign on macOS without putting Finder files into the ledger.

The original engine is part of the sealed inputs. Check both trees with the
same manifest, run that engine on a private copy, and never change the source.
"""

from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from alpha import design, run, safeguard, storage
from alpha.common import guard, sha


@contextmanager
def snapshot(folder, inputs):
    """Copy every registered regular file. No arbitrary extra files are allowed."""
    seal = folder / "complete.json"
    original = sha(seal)
    receipt = storage.confirm(folder, inputs)
    guard(
        not any(p.is_symlink() for p in folder.rglob("*")), "复核归档中不应有符号链接"
    )
    with TemporaryDirectory(prefix="alpha-replay-") as tmp:
        base = Path(tmp)
        for name in [*receipt["files"], "complete.json"]:
            path = Path(name)
            guard(not path.is_absolute() and ".." not in path.parts, "归档路径越界")
            dst = base / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            copyfile(folder / path, dst)
        guard(sha(base / "complete.json") == original, "复制期间凭证变化")
        guard(storage.confirm(base, inputs) == receipt, "副本与原件不同")
        yield base
        guard(
            original == sha(seal) == sha(base / "complete.json")
            and storage.confirm(base, inputs) == receipt
            and storage.confirm(folder, inputs) == receipt,
            "复核期间资料变化",
        )


def execute(*, verify, deep):
    if not run.HERE.exists():
        return run.run(verify=verify, deep=deep)
    guard(run.available(), "缺少分时或融资资料")
    safeguard.verify_inputs()
    design.lock()
    sources = run.receipts()
    print("在已核验的临时副本上重放，原归档只读", flush=True)
    with snapshot(run.HERE, sources) as folder:
        result = run.calculate(folder, replay=True, deep=deep)
        guard(sources == run.receipts(), "复核期间输入或实现变化")
        safeguard.verify_inputs()
    return result
