"""Measure this exact locked CPU search locally. No writes or network requests."""

import platform
import resource
import sys
from time import perf_counter

import pandas as pd

from alpha import design, panel, symbolic, training
from alpha.common import digest, guard, read


def benchmark():
    cfg = design.lock()["plan"]
    start = perf_counter()
    expected = read(training.RECORD)["digest"]
    if panel.TRAIN.exists():
        frame = pd.read_parquet(panel.TRAIN)
    else:
        x, y, _ = panel.prepare()
        frame = panel.training(x, y, cfg)
        del x, y
    loaded = perf_counter()
    result = symbolic.mine(
        frame, cfg["base"] + cfg["leaves"], config=cfg["search"], device="cpu"
    )
    elapsed = perf_counter() - loaded
    guard(digest(result) == expected, "本次训练结果与归档不一致")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "device": "cpu",
        "platform": platform.system(),
        "architecture": platform.machine(),
        "weeks": int(frame.signal.nunique()),
        "records": len(frame),
        "labeled": int(frame.y.count()),
        "leaves": len(result["features"]),
        "trials": len(result["trials"]),
        "preparation": round(loaded - start, 3),
        "seconds": round(elapsed, 3),
        "peak_mib": round(rss / (2**20 if sys.platform == "darwin" else 1024), 1),
        "digest": expected,
    }


def show():
    d = benchmark()
    print(f"本机 CPU · {d['platform']} {d['architecture']} · 结果与封存记录完全一致")
    print(
        f"{d['weeks']} 周 · {d['records']:,} 条 · 有标签 {d['labeled']:,} 条 · {d['leaves']} 个输入 · {d['trials']} 条公式"
    )
    print(
        f"单独搜索用时 {d['seconds']:.2f} 秒 · 进程峰值 {d['peak_mib']} MiB · 数据准备 {d['preparation']:.2f} 秒"
    )
    print("耗时不含数据下载、成本回测、独立复查或大语言模型训练。")
