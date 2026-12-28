"""Fixed mixtures. Selection uses only signal-time cross sections, never a label."""

from fractions import Fraction
from math import ceil, lcm

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from alpha.common import guard
from alpha.panel import FUTURE, META

ARMS = {
    "price": "原价量",
    "daily_mix": "加入日线行为",
    "genetic_mix": "加入遗传公式",
    "micro_mix": "加入五分钟量价",
    "money_mix": "加入融资行为",
    "all_mix": "同时加入四组",
}
SAMPLES = ("validation", "recent")


def rank_grid(values):
    """Twice the centred midrank, over 2n. Zero numerator means missing."""
    z = np.asarray(values, dtype=float)
    guard(not np.isinf(z).any(), "不可排名无穷值")
    denom = 2 * np.maximum(np.isfinite(z).sum(axis=0), 1)
    ranks = rankdata(z, axis=0, method="average", nan_policy="omit")
    return np.where(np.isfinite(z), 2 * ranks - 1, 0).astype(np.int64), denom


def midranks(values):
    """Within the current universe. Missing stays missing and ties share a rank."""
    top, bottom = rank_grid(values)
    return np.where(top, top / bottom, np.nan)


def individual(base, factors, good, extra):
    """Use integer numerators through the last division, also for partial coverage."""
    weight = Fraction(str(extra))
    m, d = weight.numerator, weight.denominator
    a, b = rank_grid(base)
    c, e = rank_grid(factors)
    guard(
        (a > 0).all() and d * int(b) ** 2 < 2**53 and 0 < m < d,
        "混合权重或排名范围有误",
    )
    guard(not np.any(good & (c == 0)), "单项使用了缺失排名")
    top = (d - m) * a[:, None] * e + m * c * b
    return np.where(good, top / (d * b * e), a[:, None] / b)


def as_floats(values):
    """Keep exact ties for the existing code-order rule. Refuse rounded false ties."""
    out = np.array(values, dtype=float)
    if len(set(out)) != len(out):
        guard(len(set(out)) == len(set(values)), "两个不同的精确排名转换后重合")
    return out


def one_group(signals, base, cfg):
    n, k = signals.shape
    threshold = ceil(n * cfg["minimum_coverage"])
    valid = np.isfinite(signals).sum(axis=0) >= threshold
    if not valid.any():
        return base.copy(), np.zeros(n, dtype=bool), 0
    top, bottom = rank_grid(signals[:, valid])
    observed = np.count_nonzero(top, axis=1)
    use = observed >= ceil(k * cfg["min_factor_fraction"])
    if use.sum() < threshold:
        use[:] = False
    score = base.copy()
    # Observation counts differ across columns. Sum on a common integer grid
    # with Python integers to avoid overflow and dependence on column order.
    denoms = bottom.tolist()
    unit = lcm(*denoms)
    mult = [unit // d for d in denoms]
    for i in np.flatnonzero(use).tolist():
        numerator = sum(a * m for a, m in zip(top[i].tolist(), mult, strict=True))
        score[i] = Fraction(numerator, unit * int(observed[i]))
    return score, use, int(valid.sum())


def scores(frame, catalog, cfg):
    """Account inputs have no future columns. Fallback is at a fixed weight per family."""
    fields = list(catalog)
    guard(
        frame.index.equals(pd.RangeIndex(len(frame)))
        and frame.columns.is_unique
        and not frame.duplicated(["signal", "code"]).any(),
        "混合评分行不唯一",
    )
    guard(
        not set(frame) & FUTURE,
        "含有未来收益列",
    )
    families = cfg["families"]
    ids = {
        k: [i for i, field in enumerate(fields) if catalog[field]["family"] == family]
        for k, family in families.items()
    }
    guard(
        set(families) == set(ARMS) - {"price", "all_mix"} and all(ids.values()),
        "混合组不齐",
    )
    inputs = frame[fields].to_numpy(float) * np.asarray(
        [item["direction"] for item in catalog.values()]
    )
    result = frame[META].copy()
    z = np.full((len(result), len(families) + 1), np.nan)
    decisions = []
    base = result.price.to_numpy(float)
    extra = cfg["extra"]
    guard(np.isfinite(base).all() and 0 < extra < 1, "基线分数或权重有误")
    w = Fraction(str(extra))
    for signal, ix in frame.groupby("signal", sort=False).indices.items():
        top, den = rank_grid(base[ix])
        raw = [Fraction(v, int(den)) for v in top.tolist()]
        fixed = [(1 - w) * v for v in raw]
        mixes = []
        for j, (arm, cols) in enumerate(ids.items()):
            avg, used, num = one_group(inputs[ix][:, cols], raw, cfg)
            current = [a + w * b for a, b in zip(fixed, avg, strict=True)]
            mixes.append(current)
            z[ix, j] = as_floats(current)
            decisions.append(
                {
                    "signal": signal,
                    "epoch": frame.epoch.iat[ix[0]],
                    "arm": arm,
                    "active": bool(used.any()),
                    "rows": len(ix),
                    "used": int(used.sum()),
                    "observed_factors": num,
                    "registered_factors": len(cols),
                    "fallback": int((~used).sum()),
                }
            )
        z[ix, -1] = as_floats([sum(s) / len(mixes) for s in zip(*mixes, strict=True)])
    guard(np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1, "混合分数无效")
    for j, k in enumerate([*families, "all_mix"]):
        result[k] = z[:, j]
    return result, pd.DataFrame(decisions)


def report(decisions, accounts, cfg):
    """No promotion or trading path. Gates only classify historical evidence."""
    coverage = {}
    for sample in SAMPLES:
        coverage[sample] = {}
        for arm in cfg["mix"]["families"]:
            view = decisions[(decisions.epoch == sample) & (decisions.arm == arm)]
            guard(len(view) > 0 and view.signal.is_unique, "重复或缺失混合周")
            active = int(view.active.sum())
            coverage[sample][arm] = {
                "weeks": len(view),
                "active": active,
                "rows": int(view.rows.sum()),
                "used": int(view.used.sum()),
                "fallback": float(view.fallback.sum() / view.rows.sum()),
                "ok": active >= ceil(len(view) * cfg["mix"]["minimum_coverage"]),
            }
    checks = {}
    for arm in ARMS:
        if arm == "price":
            continue
        problems = []
        valid_rows = [
            r
            for r in accounts["accounts"]
            if r["arm"] == arm and r["scenario"] in ("standard", "double")
        ]
        guard(
            {(r["sample"], r["scenario"]) for r in valid_rows}
            == {(e, s) for e in SAMPLES for s in ("standard", "double")}
            and len(valid_rows) == 4,
            "缺少成本场景",
        )
        for sample in SAMPLES:
            keys = [arm] if arm != "all_mix" else list(cfg["mix"]["families"])
            for key in keys:
                if not coverage[sample][key]["ok"]:
                    problems.append([sample, key, "coverage"])
        for row in valid_rows:
            for test, ok in (
                ("net", row["net_fen"] > 0),
                ("baseline", row["vs_price"] > 0),
                ("dd", row["open_within"]),
                ("upper", row["upper_within"]),
            ):
                if not ok:
                    problems.append([row["sample"], row["scenario"], test])
        checks[arm] = {"pass": not problems, "issues": problems}
    return {
        "coverage": coverage,
        "checks": checks,
        "passed": [k for k, v in checks.items() if v["pass"]],
    }
