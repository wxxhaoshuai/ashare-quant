"""Desk audit of the tie correction. Do not read old performance to select a version."""

import numpy as np
import pandas as pd

from alpha.common import guard, read, sha
from p0 import HOME, PLAN, PROTOCOL, WATCH
from p0.freeze import INPUTS

ALLOWED = {"b_quiet", "b_dip", "i_reversal"}


def _load(folder, name):
    file = folder / (name + ".parquet")
    check = read(folder / "complete.json")["files"]
    guard(sha(file) == check[file.name], f"修订对照表不匹配 {file.name}")
    return pd.read_parquet(file)


def _sort(frame):
    guard(
        not frame.duplicated(["signal", "code"]).any(),
        "同一周有重复股票，无法核对并列",
    )
    return frame.set_index(["signal", "code"]).sort_index()


def changed(old, new, ids):
    """Account scores are ordered descending, with ascending stock code as tie-breaker."""
    x, y = map(_sort, (old, new))
    pd.testing.assert_index_equal(x.index, y.index)
    pd.testing.assert_frame_equal(
        x.drop(columns=list(ids.values())),
        y.drop(columns=list(ids.values())),
        check_exact=True,
    )
    cols = list(ids.values())
    guard(
        all(np.isfinite(u[cols].to_numpy()).all() for u in (x, y)),
        "混合分必须包含缺失时的回退",
    )

    def ranks(v):
        return v[cols].groupby(level="signal").rank(method="first", ascending=False)

    delta = x[cols] != y[cols]
    move = ranks(x) != ranks(y)
    counts = {
        name: {"score": int(delta[col].sum()), "rank": int(move[col].sum())}
        for name, col in ids.items()
        if delta[col].any() or move[col].any()
    }
    guard(set(counts) <= ALLOWED, "并列修订改变了未申明的策略")
    return {
        "scores": int(delta.size),
        "changed": int(delta.sum().sum()),
        "ranks": int(move.sum().sum()),
        "stock_weeks": int(move.any(axis=1).sum()),
        "by_factor": counts,
    }


def compare():
    root = HOME.parent
    note = root / "precision_review.json"
    guard(sha(note) == read(PLAN)["revision"]["sha256"], "缺少原版修订依据")
    proof = read(note)
    for name, value in proof["original"].items():
        guard(sha(root / name) == value, "原版记录不一致 " + name)
    for name, value in proof["original_code"].items():
        guard(sha(root / "prior_code" / name) == value, "原版算法记录不一致 " + name)
    ids = read(PROTOCOL)["arms"]
    guard(ids == read(root / "protocol.json")["arms"], "版本间策略标识有变化")
    for folder, name in ((INPUTS, "fits"), (WATCH, "fits"), (INPUTS, "coverage")):
        orig = root / folder.name
        pd.testing.assert_frame_equal(
            _load(orig, name), _load(folder, name), check_exact=True
        )
    history = changed(_load(root / "features", "scores"), _load(INPUTS, "scores"), ids)
    for folder, name in [(INPUTS, "features"), (WATCH, "stocks")]:
        x, y = [_sort(_load(f, name)) for f in (root / folder.name, folder)]
        pd.testing.assert_frame_equal(
            x.drop(columns=sorted(ALLOWED)),
            y.drop(columns=sorted(ALLOWED)),
            check_exact=True,
        )
    before, after = [
        _load(f, "members").set_index(["signal", "code", "factor"]).sort_index()
        for f in (root / "observation", WATCH)
    ]
    pd.testing.assert_frame_equal(
        before.drop(columns="score"), after.drop(columns="score"), check_exact=True
    )
    diff = before.score.ne(after.score)
    by = diff.groupby(level="factor").sum()
    guard(set(by[by > 0].index) <= ALLOWED, "观察修订影响范围异常")
    return {
        "history": history,
        "watch": {
            "scores": len(diff),
            "changed": int(diff.sum()),
            "ranks": 0,
            "members": 0,
            "by_factor": {k: int(v) for k, v in by.items() if v},
        },
        "source": sha(note),
    }
