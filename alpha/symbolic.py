"""Bounded genetic search over same-week cross-sectional ranks.

Only the explicitly supplied training block can drive evolution. The public
transform deliberately does not look at y or at another week's observations.
A tree is a feature name or a list with a fixed operator plus its operands.
Neither expressions nor column names are ever evaluated as Python.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd

VERSION = "alpha-symbolic-v1"
DEFAULTS = {
    "seed": 20261226,
    "population": 112,
    "generations": 6,
    "keep": 6,
    "max_depth": 3,
    "max_nodes": 11,
    "max_corr": 0.80,
    "min_names": 30,
    "min_coverage": 0.80,
    "folds": 4,
}
BASE = (
    "turn_20",
    "turn_ratio",
    "CORR20",
    "CORD30",
    "close20",
    "up20",
    "volume_ratio",
    "agreement",
)
DAILY = (
    "d_efficiency",
    "d_draw_resist",
    "d_down_dry",
    "d_absorb",
    "d_fade",
    "d_churn",
    "d_clv_shift",
    "d_quiet_push",
    "d_recovery",
    "d_night",
    "d_vwap",
    "d_impact",
    "d_lift",
    "d_shock",
    "d_persist",
    "d_follow",
    "d_spread",
    "d_up_share",
)
ALLOWED = frozenset(BASE + DAILY)
# The caller constructs weekly signal dates and verifies t+21 is in training.
# This additional ceiling stops a full post-2021 research panel being passed by mistake.
TRAIN_END = "2021-12-31"
KEYS = ("signal", "code", "industry")
UNARY = ("abs",)
BINARY = ("mean", "spread", "product", "min", "max", "gap", "gate", "shrink")
COMMUTE = frozenset(("mean", "product", "min", "max", "gap"))
RULES = {
    "leaf": "同周非缺失值升序平均秩，取 (2 × 秩 − 1) / 样本数 − 1，保留缺值",
    "operators": "均值 (a+b)/2，半差 (a−b)/2，乘积，最小，最大，距离 |a−b|/2，门控 a×(1+b)/2，衰减 a/(1+|b|)，绝对值",
    "score": "周度秩相关均值绝对值 × 0.7 + 同向最弱时间段均值 × 0.3 − (节点数−1) × 0.001 − (1−样本覆盖率) × 0.02",
    "coverage": "每段有效周比例和训练区有效标签的覆盖比例均须达标，周内对共同有效样本重排并列秩",
    "diversity": "对候选与所有输入、已选公式，取有效训练周横截面秩相关绝对值的周均值，逐一检查上限",
    "selection": "保留分数为正且相似度通过的公式，不足时留空。连续训练分段参与搜索，不能作为独立检验。",
    "missing": "缺值不填零，公式中任一叶子缺失即为空。只对有有效收益标签的股票计算训练相关性。",
    "orientation": "transform 输出公式原值。训练方向为平均秩相关系数符号，由外层检验统一应用一次。",
}


def _require(check, msg):
    if not check:
        raise ValueError(msg)


def settings(config=None):
    _require(config is None or type(config) is dict, "配置应为字典")
    c = DEFAULTS | (config or {})
    _require(c.keys() == DEFAULTS.keys(), "不支持的搜索选项")
    limits = {
        "population": (4, 512),
        "generations": (1, 20),
        "keep": (1, 32),
        "max_depth": (1, 5),
        "max_nodes": (3, 31),
        "min_names": (3, 2000),
        "folds": (2, 12),
        "seed": (0, 2**53 - 1),
    }
    for k, (lo, hi) in limits.items():
        _require(type(c[k]) is int and lo <= c[k] <= hi, "选项无效 " + k)
    for k in ("max_corr", "min_coverage"):
        _require(type(c[k]) in (int, float) and 0 < c[k] <= 1, "选项无效 " + k)
    return c


def _features(features):
    _require(
        isinstance(features, (list, tuple))
        and len(features) >= 2
        and all(isinstance(x, str) and x in ALLOWED for x in features)
        and len(set(features)) == len(features),
        "叶子必须是不重复的已登记可见特征",
    )
    return list(features)


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _rank(x):
    """NaN-preserving midranks, computed separately on each row."""
    return pd.DataFrame(x).rank(axis=1, method="average", na_option="keep").to_numpy()


def _scaled(x):
    n = np.isfinite(x).sum(axis=1, keepdims=True)
    return (2 * _rank(x) - 1) / np.maximum(n, 1) - 1


def _normal(r):
    valid = np.isfinite(r)
    counts = valid.sum(axis=1)
    values = np.where(valid, r - (counts + 1)[:, None] / 2, 0.0)
    norm = np.sqrt(np.square(values).sum(axis=1))
    return values / np.where(norm > 0, norm, 1.0)[:, None], norm > 0


def _ic(x, y, min_names):
    """Cross-sectional Spearman, reranking both columns on the intersection."""
    good = np.isfinite(x) & np.isfinite(y)
    a, ok1 = _normal(_rank(np.where(good, x, np.nan)))
    b, ok2 = _normal(_rank(np.where(good, y, np.nan)))
    use = ok1 & ok2 & (good.sum(axis=1) >= min_names)
    return np.where(use, (a * b).sum(axis=1).clip(-1.0, 1.0), np.nan)


def _shape(t):
    if isinstance(t, str):
        return 1, 0, frozenset([t])
    sub = [_shape(x) for x in t[1:]]
    return (
        1 + sum(x[0] for x in sub),
        1 + max(x[1] for x in sub),
        frozenset().union(*(x[2] for x in sub)),
    )


def _tree(op, a, b=None):
    if op in UNARY:
        return [op, a]
    if op in COMMUTE and repr(a) > repr(b):
        a, b = b, a
    return [op, a, b]


def _valid_shape(t, cfg, features):
    def check(t, depth):
        _require(depth <= cfg["max_depth"], "公式层数超过上限")
        if isinstance(t, str):
            _require(t in features, "未知叶子")
            return
        _require(
            type(t) is list
            and len(t) in (2, 3)
            and isinstance(t[0], str)
            and t[0] in (UNARY if len(t) == 2 else BINARY),
            "非法树节点",
        )
        for sub in t[1:]:
            check(sub, depth + 1)
        _require(_tree(*t) == t and (len(t) == 2 or t[1] != t[2]), "非规范节点")

    check(t, 0)
    n, _, cols = _shape(t)
    _require(n <= cfg["max_nodes"] and len(cols) >= 2, "公式过大或退化为单一指标")


def _display(t):
    if isinstance(t, str):
        return t
    a = _display(t[1])
    if t[0] == "abs":
        return f"|{a}|"
    b = _display(t[2])
    return {
        "mean": f"均值({a},{b})",
        "spread": f"半差({a},{b})",
        "product": f"({a} × {b})",
        "max": f"最大({a},{b})",
        "min": f"最小({a},{b})",
        "gap": f"距离({a},{b})",
        "gate": f"门控({a},{b})",
        "shrink": f"衰减({a},{b})",
    }[t[0]]


def _raw(t, leaves):
    if isinstance(t, str):
        return leaves[t]
    op = t[0]
    a = _raw(t[1], leaves)
    if op == "abs":
        return np.abs(a)
    b = _raw(t[2], leaves)
    if op == "mean":
        return (a + b) * 0.5
    if op == "spread":
        return (a - b) * 0.5
    if op == "product":
        return a * b
    if op == "min":
        return np.minimum(a, b)
    if op == "max":
        return np.maximum(a, b)
    if op == "gap":
        return np.abs(a - b) * 0.5
    if op == "gate":
        return a * (1 + b) * 0.5
    if op == "shrink":
        return a / (1 + np.abs(b))
    raise ValueError("未知算子")


def _eval_tree(t, leaves):
    # Stabilize ties from algebraically equivalent float operations.
    return _raw(t, leaves).round(12)


class _Panel:
    """Stable week/code ordering; ragged weeks padded only for vectorization."""

    def __init__(self, frame, features, train=False):
        _require(
            isinstance(frame, pd.DataFrame)
            and len(frame) > 0
            and frame.columns.is_unique,
            "股票周样本必须非空且列名唯一",
        )
        cols = [*KEYS, *features] + (["y"] if train else [])
        _require(set(cols) <= set(frame.columns), "输入字段缺失")
        if train:
            _require(
                len(cols) == len(frame.columns), "训练区只允许标识、标签和批准的叶子"
            )
        for col in KEYS:
            _require(
                all(isinstance(v, str) and v.strip() for v in frame[col]),
                "无效标识 " + col,
            )
        _require(not frame.duplicated(["signal", "code"]).any(), "重复股票周")
        for col in [*features] + (["y"] if train else []):
            kind = frame[col].dtype.kind
            _require(kind in "iuf", "特征与标签需为实数 " + col)
        obs = frame[cols].reset_index(drop=True).sort_values(["signal", "code"])
        self.positions = obs.index.to_numpy()
        self.days = obs.signal.unique().tolist()
        _require(
            all(date.fromisoformat(d).isoformat() == d for d in self.days),
            "日期必须是 ISO 字符串",
        )
        if train:
            _require(self.days[-1] <= TRAIN_END, "训练日期超出已冻结的挖掘区间")
            # This is only a necessary lower bound. The panel builder also
            # checks the actual exchange calendar and its observed t+21 day.
            observed = obs.loc[obs.y.notna(), "signal"].unique().astype("datetime64[D]")
            _require(
                np.all(np.busday_count(observed, TRAIN_END) >= 21),
                "20 日标签尚无法在训练期内到期",
            )
        sizes = obs.groupby("signal", sort=False).size().to_numpy()
        self.row = np.repeat(np.arange(len(sizes)), sizes)
        self.col = np.arange(len(obs)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        self.shape = (len(sizes), int(sizes.max()))
        _require(
            self.shape[0] * self.shape[1] <= max(5_000_000, 8 * len(obs)),
            "股票周异常稀疏",
        )

        def plane(col):
            x = obs[col].to_numpy(dtype=np.float64, na_value=np.nan)
            _require(not np.isinf(x).any(), "输入包含无穷值 " + col)
            matrix = np.full(self.shape, np.nan)
            matrix[self.row, self.col] = x
            return matrix

        self.leaves = {col: _scaled(plane(col)) for col in features}
        if train:
            self.y = plane("y")
            _require(
                (self.y[np.isfinite(self.y)] >= -1).all(),
                "训练标签必须是未杠杆的实际涨跌幅",
            )
            # Stable hash of sorted input rows, independent of an external index.
            h = hashlib.sha256()
            h.update(_digest([self.days, features]).encode())
            h.update(_digest(obs[list(KEYS)].values.tolist()).encode())
            block = obs[[*features, "y"]].to_numpy(
                dtype="<f8", na_value=np.nan, copy=True
            )
            block[np.isnan(block)] = np.nan
            h.update(block.tobytes(order="C"))
            self.input_hash = h.hexdigest()

    def restore(self, values):
        out = np.empty(len(self.positions), np.float64)
        out[self.positions] = values[self.row, self.col]
        return out


def _paths(t):
    yield ()
    if isinstance(t, list):
        for i, child in enumerate(t[1:], 1):
            for part in _paths(child):
                yield (i, *part)


def _sub(t, path):
    for i in path:
        t = t[i]
    return t


def _graft(t, path, value):
    if not path:
        return value
    op, a, *other = t
    if path[0] == 1:
        a = _graft(a, path[1:], value)
    else:
        other[0] = _graft(other[0], path[1:], value)
    return _tree(op, a, *other)


def _random_tree(rng, features, depth, root=True):
    if depth <= 0 or (not root and rng.random() < 0.52):
        return rng.choice(features)
    if not root and rng.random() < 0.18:
        return _tree("abs", rng.choice(features))
    a = _random_tree(rng, features, depth - 1, False)
    b = _random_tree(rng, features, depth - 1, False)
    return _tree(rng.choice(BINARY), a, b)


def _draw(rng, parents, features, depth):
    if not parents or rng.random() < 0.18:
        return _random_tree(rng, features, depth), "random", []

    def tournament():
        return min(rng.choices(parents, k=4), key=_order)

    left = tournament()
    main = left["tree"]
    path = rng.choice(list(_paths(main)))
    if len(parents) > 1 and rng.random() < 0.55:
        right = tournament()
        donor = right["tree"]
        graft = _sub(donor, rng.choice(list(_paths(donor))))
        return _graft(main, path, graft), "crossover", [left["id"], right["id"]]
    base = _sub(main, path)
    if isinstance(base, list) and len(base) == 3 and rng.random() < 0.40:
        graft = _tree(rng.choice(BINARY), *base[1:])
    else:
        graft = _random_tree(rng, features, depth - len(path), False)
    return _graft(main, path, graft), "mutation", [left["id"]]


def _order(row):
    return (-row["score"], row["nodes"], row["id"])


def _weekly_ranks(x, valid_y):
    """Compact canonical doubled midranks for equality and sign-flip checks."""
    r = _rank(np.where(valid_y, x, np.nan))
    count = np.isfinite(r).sum(axis=1, keepdims=True)
    centered = np.where(np.isfinite(r), 2 * r - count - 1, 0).astype("<i4")
    first = np.flatnonzero(centered)
    if len(first) and centered.flat[first[0]] < 0:
        centered *= -1
    h = hashlib.sha256(centered.tobytes())
    h.update(np.packbits(np.isfinite(r)).tobytes())
    return r, h.hexdigest()


def _fixed(x):
    return float(round(float(x), 12)) if np.isfinite(x) else None


class _Fitness:
    def __init__(self, panel, cfg):
        self.panel = panel
        self.cfg = cfg
        self.valid_y = np.isfinite(panel.y)
        enough = self.valid_y.sum(axis=1) >= cfg["min_names"]
        self.ranks, self.good = _normal(_rank(panel.y))
        self.good &= enough
        self.folds = np.array_split(np.flatnonzero(self.good), cfg["folds"])
        _require(all(len(f) > 0 for f in self.folds), "有效训练周不足")
        self.seen = {}
        self.eligible_n = int(self.valid_y[self.good].sum())

    def evaluate(self, t, idx, generation, operation, parents):
        x = _eval_tree(t, self.panel.leaves)
        r, fingerprint = _weekly_ranks(x, self.valid_y)
        xr, xgood = _normal(r)
        good = np.isfinite(r)
        # Rerank y only on the weeks whose cross-section differs.
        missing = np.any(self.valid_y & ~good, axis=1)
        y_rank = self.ranks
        valid = self.good.copy()
        if missing.any():
            subset = np.where(good[missing], self.panel.y[missing], np.nan)
            y_rank = self.ranks.copy()
            ranks, ok = _normal(_rank(subset))
            y_rank[missing] = ranks
            valid[missing] &= ok
        valid &= xgood & (good.sum(axis=1) >= self.cfg["min_names"])
        weekly = (xr * y_rank).sum(axis=1).clip(-1.0, 1.0)
        weekly[~valid] = np.nan
        means = [
            _fixed(np.mean(weekly[f][valid[f]])) if valid[f].any() else None
            for f in self.folds
        ]
        counts = [int(valid[f].sum()) for f in self.folds]
        coverage = float(good[self.good].sum() / self.eligible_n)
        n, depth, _ = _shape(t)
        values = weekly[valid]
        mu = _fixed(values.mean()) if len(values) else None
        sd = _fixed(values.std(ddof=1)) if len(values) > 1 else None
        sign = -1 if mu is not None and mu < 0 else 1
        hit = _fixed(np.mean(sign * values.round(12) > 0)) if len(values) else None
        floor = min(sign * m for m in means) if None not in means else None
        score = None
        if floor is not None:
            score = _fixed(
                0.7 * abs(mu) + 0.3 * floor - 0.001 * (n - 1) - 0.02 * (1 - coverage)
            )
        reason = ""
        minimum = self.cfg["min_coverage"]
        if (
            score is None
            or coverage < minimum
            or any(valid[f].mean() < minimum for f in self.folds)
        ):
            reason = "coverage"
        duplicate = self.seen.get(fingerprint)
        if duplicate:
            reason = "same_rank"
        self.seen.setdefault(fingerprint, idx)
        return {
            "id": idx,
            "generation": generation,
            "operation": operation,
            "parents": parents,
            "tree": t,
            "formula": _display(t),
            "nodes": n,
            "depth": depth,
            "direction": sign,
            "score": score,
            "ic": mu,
            "sd": sd,
            "hit": hit,
            "weeks": len(values),
            "coverage": _fixed(coverage),
            "fold_ic": means,
            "fold_weeks": counts,
            "reason": reason,
            "duplicate_of": duplicate,
            "weekly_ic": [_fixed(v) for v in weekly],
        }


def _survivors(panel, fitness, trials, cfg):
    """Apply a fixed training-only similarity rule to both leaves and accepted trees."""
    eligible = sorted(
        (r for r in trials if not r["reason"] and r["score"] > 0), key=_order
    )
    comparisons = {}

    def pack(tree):
        x = np.where(fitness.valid_y, _eval_tree(tree, panel.leaves), np.nan)
        r, good = _normal(_rank(x))
        valid = np.isfinite(x)
        return (
            x,
            valid,
            r,
            good & (valid.sum(axis=1) >= cfg["min_names"]) & fitness.good,
        )

    for feature in panel.leaves:
        comparisons[feature] = pack(feature)
    chosen = []
    for row in eligible:
        x, mask, r, ok = pack(row["tree"])
        best, match = 0.0, None
        for key, (x2, mask2, r2, ok2) in comparisons.items():
            same = np.all(mask == mask2, axis=1)
            good = same & ok & ok2
            total = float(np.abs((r[good] * r2[good]).sum(axis=1)).sum())
            count = int(np.count_nonzero(good))
            diff = (~same) & ok & ok2
            if diff.any():
                pair = _ic(x[diff], x2[diff], cfg["min_names"])
                total += float(np.nansum(np.abs(pair)))
                count += int(np.isfinite(pair).sum())
            if count and total / count > best:
                best, match = total / count, key
            if best > cfg["max_corr"]:
                break
        row["compared_to"] = match
        row["correlation"] = _fixed(best)
        if best > cfg["max_corr"]:
            row["reason"] = "correlated"
            continue
        factor_id = f"gp_{len(chosen) + 1:02d}"
        comparisons[factor_id] = (x, mask, r, ok)
        chosen.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "tree",
                        "formula",
                        "direction",
                        "score",
                        "ic",
                        "fold_ic",
                        "coverage",
                        "weeks",
                        "nodes",
                        "correlation",
                        "compared_to",
                    )
                },
                "id": factor_id,
                "trial": row["id"],
            }
        )
        row["retained_as"] = factor_id
        if len(chosen) == cfg["keep"]:
            break
    return chosen


def _evolve(panel, features, cfg):
    rng = random.Random(cfg["seed"])
    fit = _Fitness(panel, cfg)
    baseline = [fit.evaluate(name, name, 0, "leaf", []) for name in features]
    trials = []
    generations = []
    parents = []
    seen = set()
    rejects = Counter()
    for generation in range(1, cfg["generations"] + 1):
        batch = []
        # A bounded proposal budget allows tiny feature sets and shallow grammars.
        budget = cfg["population"] * 100
        for _ in range(budget):
            tree, operation, ids = _draw(rng, parents, features, cfg["max_depth"])
            try:
                _valid_shape(tree, cfg, features)
            except ValueError:
                rejects["shape"] += 1
                continue
            signature = repr(tree)
            if signature in seen:
                rejects["syntax_duplicate"] += 1
                continue
            seen.add(signature)
            idx = f"g{generation:02d}_{len(batch) + 1:03d}"
            batch.append(fit.evaluate(tree, idx, generation, operation, ids))
            if len(batch) == cfg["population"]:
                break
        if not batch:
            break
        trials.extend(batch)
        passing = [r for r in batch if not r["reason"]]
        elite = sorted(
            [*passing, *parents[: max(1, cfg["population"] // 12)]], key=_order
        )
        parents = elite[: max(2, cfg["population"] // 3)]
        generations.append(
            {
                "generation": generation,
                "tried": len(batch),
                "eligible": len(passing),
                "operations": dict(Counter(r["operation"] for r in batch)),
                "best": parents[0]["id"] if parents else None,
                "best_score": parents[0]["score"] if parents else None,
            }
        )
    chosen = _survivors(panel, fit, trials, cfg)
    return {
        "version": VERSION,
        "config": cfg,
        "features": features,
        "rules": RULES.copy(),
        "train": {
            "rows": len(panel.positions),
            "weeks": len(panel.days),
            "valid_weeks": int(fit.good.sum()),
            "labels": int(fit.valid_y.sum()),
            "first": panel.days[0],
            "last": panel.days[-1],
            "days": panel.days,
            "sha256": panel.input_hash,
            "folds": [[panel.days[f[0]], panel.days[f[-1]]] for f in fit.folds],
        },
        "baselines": baseline,
        "trials": trials,
        "attempts": len(trials),
        "operations": dict(Counter(r["operation"] for r in trials)),
        "skipped_proposals": dict(rejects),
        "generations": generations,
        "selected": chosen,
        "selection_sha256": _digest(chosen),
    }


def mine(frame, features, *, config=None, device="cpu"):
    """Discover formulas using the training slice only. CPU is authoritative.

    An explicit device='gpu5090' also runs a read-only guarded torch validation.
    The GPU never decides which candidates advance.
    """
    _require(device in ("cpu", "gpu5090"), "设备须为 cpu 或 gpu5090")
    cfg = settings(config)
    names = _features(features)
    panel = _Panel(frame, names, train=True)
    result = _evolve(panel, names, cfg)
    if device == "gpu5090":
        from alpha.gpu5090 import audit

        result["gpu_audit"] = audit(frame, result)
    return result


def _selected(result):
    _require(result["version"] == VERSION, "符号模型版本不符")
    cfg = settings(result["config"])
    names = _features(result["features"])
    chosen = result["selected"]
    _require(type(chosen) is list and len(chosen) <= cfg["keep"], "入选数目无效")
    for i, row in enumerate(chosen, 1):
        _valid_shape(row["tree"], cfg, names)
        _require(
            row["id"] == f"gp_{i:02d}"
            and type(row["direction"]) is int
            and row["direction"] in (-1, 1)
            and _display(row["tree"]) == row["formula"],
            "公式或方向不一致",
        )
    _require(_digest(chosen) == result["selection_sha256"], "保留公式校验不通过")
    return chosen


def transform(frame, result):
    """Compute raw (unoriented) values with the same index and order as frame."""
    chosen = _selected(result)
    panel = _Panel(frame, result["features"])
    values = {
        r["id"]: panel.restore(_eval_tree(r["tree"], panel.leaves)) for r in chosen
    }
    return pd.DataFrame(values, index=frame.index)


def catalog(result):
    return {
        row["id"]: {
            "name": f"遗传组合 {i:02d}",
            "formula": row["formula"],
            "direction": row["direction"],
        }
        for i, row in enumerate(_selected(result), 1)
    }


def verify(frame, result):
    """Recompute every training attempt offline, not just the winning formulas."""
    _selected(result)
    fresh = mine(frame, result["features"], config=result["config"])
    payload = {k: v for k, v in result.items() if k != "gpu_audit"}
    _require(_digest(fresh) == _digest(payload), "训练输入、候选轨迹或分数变化")
    return _digest(fresh)
