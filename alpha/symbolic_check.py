"""Independent in-process SciPy replay of all trained candidate scores.

Shared input checks and the public grammar bound the input. Recompute ranks,
expressions, intersections, scores and survivor similarities separately from
the search. This is an arithmetic audit, not an out-of-sample validation.
"""

import numpy as np
from scipy.stats import rankdata

from alpha import symbolic as gp
from alpha.common import digest, guard

TOL = 1e-11


def _rank(values, mask):
    # Invalid observations sort after all valid values, so they cannot affect
    # ranks or tie counts. Center by the number of observed values in each week.
    r = rankdata(np.where(mask, values, np.inf), axis=-1, method="average")
    return np.where(mask, r - (mask.sum(axis=-1, keepdims=True) + 1) / 2, 0.0)


def _corr(x, y, minimum):
    mask = np.isfinite(x) & np.isfinite(y)
    a, b = _rank(np.stack((x, y)), mask)
    denominator = np.sqrt(np.square(a).sum(axis=1) * np.square(b).sum(axis=1))
    return np.divide(
        (a * b).sum(axis=1),
        denominator,
        out=np.full(len(x), np.nan),
        where=(denominator > 0) & (mask.sum(axis=1) >= minimum),
    )


def _formula(tree, values):
    if isinstance(tree, str):
        return values[tree]
    ops = {
        "abs": np.abs,
        "mean": lambda a, b: (a + b) / 2,
        "spread": lambda a, b: (a - b) / 2,
        "gap": lambda a, b: abs(a - b) / 2,
        "gate": lambda a, b: a * (1 + b) / 2,
        "shrink": lambda a, b: a / (1 + abs(b)),
        "product": np.multiply,
        "min": np.minimum,
        "max": np.maximum,
    }
    return ops[tree[0]](*(_formula(t, values) for t in tree[1:]))


def _matrix(frame, panel, field):
    values = np.full(panel.shape, np.nan)
    values[panel.row, panel.col] = frame[field].to_numpy(dtype=float, na_value=np.nan)[
        panel.positions
    ]
    valid = np.isfinite(values)
    # Use the specified order of float operations before rounding each root.
    n = valid.sum(axis=1, keepdims=True)
    doubled = _rank(values, valid) * 2 + n
    return np.where(valid, doubled / np.maximum(n, 1) - 1, np.nan)


def _close(found, expected, context):
    actual = np.asarray(found, dtype=float)
    known = np.asarray(expected, dtype=float)
    guard(
        actual.shape == known.shape
        and np.allclose(actual, known, rtol=0, atol=TOL, equal_nan=True),
        "独立复核不同 " + context,
    )
    return float(np.max(np.abs(actual - known), initial=0, where=np.isfinite(actual)))


def _mean(x):
    valid = x[np.isfinite(x)]
    return float(valid.mean()) if valid.size else np.nan


def _check_score(item, ic, coverage, folds):
    mu = _mean(ic)
    mean = round(mu, 12)
    direction = -1 if mean < 0 else 1
    fold_ic = [_mean(ic[f]) for f in folds]
    guard(
        direction == item["direction"] and int(np.isfinite(ic).sum()) == item["weeks"],
        "方向或周数不符",
    )
    _close(fold_ic, item["fold_ic"], "训练分段")
    score = (
        0.7 * abs(mu)
        + 0.3 * np.min(np.array(fold_ic) * direction)
        - 0.001 * (item["nodes"] - 1)
        - 0.02 * (1 - coverage)
    )
    _close(
        [mu, coverage, score],
        [item["ic"], item["coverage"], item["score"]],
        "均值、覆盖率或评分",
    )


def check(frame, result):
    """Return a JSON-safe local audit, rejecting changed training data or scores."""
    selected = gp._selected(result)
    cfg = result["config"]
    minimum = cfg["min_names"]
    names = result["features"]
    panel = gp._Panel(frame, names, train=True)
    guard(
        panel.input_hash == result["train"]["sha256"]
        and panel.days == result["train"]["days"],
        "训练输入或周表不同",
    )
    guard(
        result["attempts"] == len(result["trials"])
        and len(result["baselines"]) == len(names),
        "记录数不同",
    )
    y = panel.y
    good = np.isfinite(_corr(y, y, minimum))
    folds = np.array_split(np.flatnonzero(good), cfg["folds"])
    guard(all(len(f) for f in folds), "训练分段不足")
    leaves = {key: _matrix(frame, panel, key) for key in names}
    surviving = {r["trial"]: r for r in selected}
    guard(len(surviving) == len(selected), "入选记录重复")
    scores = {}
    max_error = 0.0
    valid = 0
    for trial in [*result["baselines"], *result["trials"]]:
        tree = trial["tree"]
        if trial["operation"] == "leaf":
            guard(tree in names and tree == trial["id"], "未知输入")
        else:
            gp._valid_shape(tree, cfg, names)
        raw = np.round(_formula(tree, leaves), 12)
        ic = _corr(raw, y, minimum)
        err = _close(ic, trial["weekly_ic"], trial["id"])
        coverage = float(np.isfinite(raw[good])[np.isfinite(y[good])].mean())
        _check_score(trial, ic, coverage, folds)
        if trial["operation"] != "leaf":
            valid += int(np.isfinite(ic).sum())
            max_error = max(max_error, err)
        if trial["id"] in surviving:
            winner = surviving[trial["id"]]
            guard(
                winner["tree"] == tree
                and not trial["reason"]
                and trial["retained_as"] == winner["id"],
                "入选记录或语法树不同",
            )
            _check_score(winner, ic, coverage, folds)
            scores[winner["id"]] = raw
    guard(len(scores) == len(selected), "缺少入选记录")
    # For the public transform, remove the label and independently check every
    # score including the rows that were ineligible for fitting.
    out = gp.transform(frame.drop(columns=["y"]), result)
    guard(out.index.equals(frame.index), "回放样本错位")
    mask = np.isfinite(y) & good[:, None]
    comparisons = {k: np.where(mask, x.round(12), np.nan) for k, x in leaves.items()}
    count = 0
    checks = {}
    for item in selected:
        key = item["id"]
        x = scores[key]
        _close(
            x[panel.row, panel.col], out[key].to_numpy()[panel.positions], "无标签回放"
        )
        x = np.where(mask, x, np.nan)
        corr = {
            other: _mean(abs(_corr(x, z, minimum))) for other, z in comparisons.items()
        }
        best = max([0.0, *[v for v in corr.values() if np.isfinite(v)]])
        _close(best, item["correlation"], "相似度")
        guard(best <= cfg["max_corr"] + TOL, "入选公式相似度超过上限")
        if best > 0:
            _close(corr[item["compared_to"]], best, "最近的因子")
        count += len(corr)
        comparisons[key] = x
        checks[key] = {"closest": item["compared_to"], "correlation": best}
    return {
        "status": "checked",
        "engine": "scipy.stats.rankdata",
        "result_digest": digest(result),
        "rows": len(frame),
        "weeks": len(panel.days),
        "baselines": len(names),
        "trials": result["attempts"],
        "pairs_checked": valid,
        "max_weekly_error": max_error,
        "tolerance": TOL,
        "similarity_comparisons": count,
        "selected": checks,
    }
