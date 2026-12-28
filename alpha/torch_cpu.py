"""Optional independent CPU-only calculation in a separate local PyTorch environment.

Use a matching Python/pandas stack to read the training table. Never performs
network access, device setup for a GPU, broker operations or dependency installation.
"""

import platform
from time import perf_counter

from alpha import OUT, gpu5090, gpu_worker, panel
from alpha.common import guard, read, sha


def audit():
    import pandas as pd
    import torch

    folder = OUT / "directional"
    search = folder / "search.json"
    receipt = read(folder / "search_receipt.json")
    guard(sha(search) == receipt["file"], "训练文件变化")
    x, y, trees = gpu5090._arrays(pd.read_parquet(panel.TRAIN), read(search))
    result = read(search)
    t0 = perf_counter()
    with torch.inference_mode():
        found = gpu_worker.calculate(
            torch,
            torch.from_numpy(x),
            torch.from_numpy(y),
            trees,
            result["config"]["min_names"],
        )
    proof = gpu5090._compare(found, result)
    return dict(
        proof,
        engine="torch",
        device="cpu",
        version=str(torch.__version__),
        platform=platform.machine(),
        seconds=round(perf_counter() - t0, 3),
    )


if __name__ == "__main__":
    import json

    print(json.dumps(audit(), ensure_ascii=False))
