"""Opt-in CUDA numerical audit, only in the current Python process.

No network, files or external command line tools. The canonical symbolic
search runs on CPU. A busy or unverifiable local device is left unused.
"""

import sys

import numpy as np

from alpha.gpu_worker import calculate
from alpha.symbolic import _Panel, _rank, _require, _selected, _valid_shape

CAP = 512 * 1024 * 1024


def _idle(info):
    return (
        "RTX 5090" in info["name"]
        and 8192 <= info["free_mib"] <= info["total_mib"]
        and 0 <= info["utilization_pct"] <= 20
    )


def probe():
    if sys.platform == "darwin":
        return {"status": "unavailable", "reason": "macOS"}
    try:
        import torch

        if not torch.cuda.is_available():
            return {"status": "unavailable", "reason": "no CUDA"}
        name = torch.cuda.get_device_name(0)
        if "RTX 5090" not in name:
            return {"status": "unavailable", "reason": "not RTX 5090"}
        usage = torch.cuda.utilization(0)
        free, total = torch.cuda.mem_get_info(0)
        info = {
            "name": name,
            "total_mib": int(total // 2**20),
            "free_mib": int(free // 2**20),
            "utilization_pct": int(usage),
        }
        return {"status": "ready" if _idle(info) else "busy", "device": info}
    except (
        ImportError,
        RuntimeError,
        AttributeError,
        OSError,
        ValueError,
        TypeError,
    ) as err:
        return {"status": "unavailable", "reason": type(err).__name__}


def _arrays(frame, result):
    _selected(result)
    names = result["features"]
    panel = _Panel(frame, names, train=True)
    _require(panel.input_hash == result["train"]["sha256"], "复核训练输入不一致")
    trials = result["trials"]
    _require(
        0 < len(trials) <= 1500 and panel.y.size <= 200000, "超过单次小显存复核容量"
    )

    def index(t):
        if isinstance(t, str):
            return names.index(t)
        return [t[0], *(index(v) for v in t[1:])]

    trees = []
    for row in trials:
        _valid_shape(row["tree"], result["config"], names)
        trees.append(index(row["tree"]))
    return np.stack(list(panel.leaves.values())), _rank(panel.y), trees


def _compare(found, result):
    expected = np.array([r["weekly_ic"] for r in result["trials"]], dtype=np.float64)
    _require(
        expected.shape == found.shape
        and np.array_equal(np.isnan(expected), np.isnan(found))
        and not np.isinf(found).any(),
        "GPU 周数、缺失掩码或列数不一致",
    )
    valid = np.isfinite(expected)
    _require(valid.any(), "没有可比较的训练周")
    largest = float(np.max(np.abs(expected[valid] - found[valid])))
    _require(largest < 1e-10, f"GPU 与 CPU 周度秩相关不同，最大差 {largest:.5g}")
    return {
        "status": "checked",
        "trials": len(found),
        "weeks": found.shape[1],
        "pairs_checked": int(valid.sum()),
        "max_error": largest,
        "training_sha256": result["train"]["sha256"],
    }


def audit(frame, result):
    """Require measurable local GPU load and a fresh CUDA allocator."""
    info = probe()
    if info["status"] != "ready":
        return info
    import torch

    cuda = torch.cuda
    if cuda.memory_reserved(0) or not hasattr(cuda, "get_per_process_memory_fraction"):
        return {
            "status": "unavailable",
            "reason": "cannot safely limit local allocator",
        }
    x, y, trees = _arrays(frame, result)
    info = probe()
    if info["status"] != "ready":
        return info
    prior = cuda.get_per_process_memory_fraction(0)
    cuda.set_per_process_memory_fraction(
        min(prior, CAP / cuda.get_device_properties(0).total_memory), 0
    )
    try:
        with torch.inference_mode():
            out = calculate(
                torch,
                torch.as_tensor(x, device="cuda:0"),
                torch.as_tensor(y, device="cuda:0"),
                trees,
                result["config"]["min_names"],
            )
        info["device"].update(
            torch=str(torch.__version__), allocator_cap_mib=CAP // 2**20
        )
        return {**_compare(out, result), "device": info["device"]}
    finally:
        cuda.set_per_process_memory_fraction(prior, 0)
        with cuda.device(0):
            cuda.empty_cache()
