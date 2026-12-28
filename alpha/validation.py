"""Weekly rank diagnostics and simultaneous calendar-block inference.

All sorts use contemporaneous scores. Future outcomes are merged by verified keys
only after portfolios have been defined. No future return funds a transaction.
"""

from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from alpha.blend import SAMPLES, midranks
from alpha.common import guard
from alpha.daily import CONTROLS, ratio
from alpha.panel import FUTURE, KEYS


def _corr(x, y):
    """Column-wise correlation, refusing constant and near-zero residuals."""
    z = x - x.mean(0)
    v = y - y.mean()
    norm = np.linalg.norm(z, axis=0) * np.linalg.norm(v)
    return np.clip(
        np.divide(v @ z, norm, out=np.full(z.shape[1], np.nan), where=norm > 1e-12),
        -1,
        1,
    )


def partial(x, y, industry, controls):
    """FWL on midranks, centering every explanatory column within its industry."""
    n = len(x)
    ranks = (rankdata(np.column_stack((x, y, controls)), axis=0) - 0.5) / n
    _, codes, cnt = np.unique(industry, return_inverse=True, return_counts=True)
    guard(cnt.min() >= 3, "计算残差时行业样本过少")
    totals = np.zeros((len(cnt), ranks.shape[1]))
    np.add.at(totals, codes, ranks)
    centered = ranks - (totals / cnt[:, None])[codes]
    cut = x.shape[1] + 1
    z, d = centered[:, :cut], centered[:, cut:]
    # lstsq tolerates collinear controls. Remove numerical dust in exact spans.
    residual = z - d @ np.linalg.lstsq(d, z, rcond=1e-10)[0]
    residual[:, np.linalg.norm(residual, axis=0) < 1e-9] = 0
    return _corr(residual[:, :-1], residual[:, -1])


def _baskets(x, y, coverage, q):
    """Do not assign another stock to the group when the outcome is absent."""
    ranks = midranks(x)
    outcomes = np.isfinite(y)[:, None]

    def portfolio(mask):
        n = mask.sum(0)
        seen = mask & outcomes
        active = seen.sum(0)
        mean = ratio(np.where(seen, y[:, None], 0.0).sum(0), active)
        return np.where((n > 0) & (active >= n * coverage), mean, np.nan), n, active

    top, top_n, top_seen = portfolio(ranks >= 1 - q)
    bottom, bottom_n, bottom_seen = portfolio(ranks <= q)
    equal, _, _ = portfolio(np.ones_like(x, dtype=bool))
    return {
        "top": top,
        "bottom": bottom,
        "pool": equal,
        "edge": top - equal,
        "spread": top - bottom,
        "top_n": top_n,
        "bottom_n": bottom_n,
        "top_seen": top_seen,
        "bottom_seen": bottom_seen,
    }


def cross(x, y, industry, controls, cfg):
    """Partition columns by common complete-case mask to avoid imputation."""
    n, k = x.shape
    guard(
        n == len(y) == len(industry) == len(controls)
        and not np.isinf(x).any()
        and not np.isinf(y).any(),
        "截面长度或取值无效",
    )
    coverage = cfg["minimum_coverage"]
    minimum = max(cfg["minimum_names"], ceil(n * coverage))
    eligible = np.isfinite(x)
    observed = eligible & np.isfinite(y)[:, None]
    available, paired = eligible.sum(0), observed.sum(0)
    ic, residual = np.full(k, np.nan), np.full(k, np.nan)
    n_valid = np.zeros(k, dtype=int)
    views = _baskets(x, y, coverage, cfg["quantile"])
    for col in ("top", "bottom", "pool", "edge", "spread"):
        views[col][paired < minimum] = np.nan
    keys = {}
    for j in np.flatnonzero(paired >= minimum):
        keys.setdefault(observed[:, j].tobytes(), []).append(j)
    controls_ok = np.isfinite(controls).all(1)
    for cols in keys.values():
        group = observed[:, cols[0]]
        xx = x[group][:, cols]
        yy = y[group]
        ic[cols] = _corr(rankdata(xx, axis=0), rankdata(yy))
        ix = np.flatnonzero(group & controls_ok)
        _, index, counts = np.unique(
            industry[ix], return_inverse=True, return_counts=True
        )
        ix = ix[counts[index] >= 3]
        n_valid[cols] = len(ix)
        if len(ix) >= minimum:
            residual[cols] = partial(x[ix][:, cols], y[ix], industry[ix], controls[ix])
    return {
        "available": available,
        "paired": paired,
        "partial_n": n_valid,
        "ic": ic,
        "residual": residual,
        **views,
    }


def weekly(frame, target, catalog, cfg):
    guard(
        frame[KEYS + ["epoch"]].equals(target[KEYS + ["epoch"]])
        and not frame.duplicated(KEYS).any(),
        "验证标签或股票周重复错位",
    )
    guard(
        not set(frame) & FUTURE,
        "特征中不允许未来值",
    )
    names = list(catalog)
    ind = frame.industry.to_numpy(str)
    values = frame[names].to_numpy(float) * [i["direction"] for i in catalog.values()]
    controls = frame[CONTROLS].to_numpy(float)
    pieces = []
    weeks = frame.groupby("signal", sort=True).indices
    for h in cfg["horizons"]:
        end = target[f"end{h}"].to_numpy()
        y = target[f"y{h}"].to_numpy(float)
        guard(not np.isfinite(y[end == ""]).any(), "未到期行有标签")
        for day, ix in weeks.items():
            j = ix[0]
            guard((end[ix] == end[j]).all(), "同周多个到期日")
            if not end[j]:
                continue
            execute = frame.execute.iat[j]
            guard(
                day < execute < end[j] and frame.epoch.iat[j] != "snapshot",
                "验证时钟异常",
            )
            d = cross(values[ix], y[ix], ind[ix], controls[ix], cfg)
            data = {
                "signal": day,
                "execute": execute,
                "end": end[j],
                "year": execute[:4],
                "state": frame.state.iat[j],
                "epoch": frame.epoch.iat[j],
                "horizon": h,
                "factor": names,
                "size": len(ix),
                "endpoints": np.isfinite(y[ix]).sum(),
                **d,
            }
            pieces.append(pd.DataFrame(data))
    result = pd.concat(pieces, ignore_index=True)
    guard(not result.duplicated(["signal", "horizon", "factor"]).any(), "统计重复")
    return result


def weights(n, block, replications, seed):
    """Row b counts the times each calendar position appeared in draw b."""
    guard(1 <= block <= n and replications >= 2, "分块长度不适用")
    gen = np.random.default_rng(seed)
    starts = gen.integers(0, n, (replications, ceil(n / block)))
    ix = ((starts[:, :, None] + np.arange(block)) % n).reshape(replications, -1)[:, :n]
    w = np.zeros((len(ix), n), np.float64)
    np.add.at(w, (np.arange(len(ix))[:, None], ix), 1.0)
    return w


def bootstrap(mat, block, cfg, seed):
    """Two-sided max-|t| with a common bootstrap standard error per factor.

    Missing factors share the same weekly calendar as all the others. A factor
    with an undefined resample or zero variance cannot pass this screen.
    """
    n, k = mat.shape
    counts = np.isfinite(mat).sum(0)
    minimum = max(cfg["minimum_weeks"], ceil(n * cfg["minimum_week_fraction"]))
    eligible = np.flatnonzero(counts >= minimum)
    lo = np.full(k, np.nan)
    hi = np.full(k, np.nan)
    error = np.full(k, np.nan)
    meta = {
        "block": block,
        "weeks": n,
        "threshold": minimum,
        "eligible": len(eligible),
        "effective": 0,
        "replications": cfg["replications"],
        "seed": seed,
        "critical": None,
        "undefined": 0,
    }
    if len(eligible):
        w = weights(n, block, cfg["replications"], seed)
        sample = mat[:, eligible]
        means = np.nanmean(sample, axis=0)
        denom = w @ np.isfinite(sample).astype(float)
        values = ratio(w @ np.nan_to_num(sample), denom)
        se = values.std(0, ddof=1)
        good = np.isfinite(se) & (se > 1e-12)
        hit = eligible[good]
        meta.update(effective=len(hit), undefined=int((~np.isfinite(se)).sum()))
        if len(hit):
            extreme = np.abs((values[:, good] - means[good]) / se[good]).max(1)
            critical = float(np.quantile(extreme, 1 - cfg["alpha"], method="higher"))
            error[hit] = se[good]
            lo[hit] = means[good] - critical * se[good]
            hi[hit] = means[good] + critical * se[good]
            meta["critical"] = critical
    return lo, hi, error, meta


def _aggregate(z, groups):
    summary = (
        z.groupby(groups, sort=False, dropna=False)
        .agg(
            weeks=("signal", "size"),
            total=("size", "sum"),
            available=("available", "sum"),
            paired=("paired", "sum"),
            control_rows=("partial_n", "sum"),
            rank_weeks=("ic", "count"),
            valid=("residual", "count"),
            spread_weeks=("spread", "count"),
            raw=("ic", "mean"),
            residual=("residual", "mean"),
            std=("residual", "std"),
            top=("top", "mean"),
            bottom=("bottom", "mean"),
            spread=("spread", "mean"),
            pool=("pool", "mean"),
            edge=("edge", "mean"),
            positive=(
                "residual",
                lambda x: (x.dropna() > 0).mean() if x.count() else np.nan,
            ),
            positive_spread=(
                "spread",
                lambda x: (x.dropna() > 0).mean() if x.count() else np.nan,
            ),
        )
        .reset_index()
    )
    summary["coverage"] = summary.available / summary.total
    summary["paired_fraction"] = summary.paired / summary.total
    return summary


def _safe(rows):
    return rows.astype(object).where(rows.notna(), None).to_dict("records")


def summarize(observations, catalog, cfg):
    names = list(catalog)
    keys = ["epoch", "horizon", "factor"]
    totals = _aggregate(observations, keys)
    primary = observations.loc[observations.horizon == cfg["main"]]
    grouped = {
        field: _safe(_aggregate(primary, keys + [field])) for field in ("year", "state")
    }
    calibrations = {}
    for s, sample in enumerate(SAMPLES):
        current = primary.loc[primary.epoch == sample]
        mat = (
            current.pivot(index="signal", columns="factor", values="residual")
            .reindex(columns=names)
            .sort_index()
        )
        guard(len(mat) >= cfg["minimum_weeks"], "到期周过少")
        ix = totals.index[(totals.epoch == sample) & (totals.horizon == cfg["main"])]
        guard(totals.loc[ix, "factor"].to_list() == names, "因子检验顺序变化")
        meta = []
        for block in cfg["block_weeks"]:
            lo, hi, se, report = bootstrap(
                mat.to_numpy(float), block, cfg, cfg["seed"] + s * 1000 + block
            )
            meta.append(report)
            for col, value in (("low", lo), ("high", hi), ("se", se)):
                totals.loc[ix, f"{col}{block}"] = value
        calibrations[sample] = meta
    rows = _safe(totals)
    lookup = {(r["epoch"], r["factor"]): r for r in rows if r["horizon"] == cfg["main"]}
    decisions = {}
    for name in names:
        issues = []
        for sample in SAMPLES:
            r = lookup[sample, name]
            required = max(
                cfg["minimum_weeks"], ceil(r["weeks"] * cfg["minimum_week_fraction"])
            )
            if r["valid"] < required:
                issues.append([sample, "coverage"])
            elif any(
                r[f"low{b}"] is None or r[f"low{b}"] <= 0 for b in cfg["block_weeks"]
            ):
                issues.append([sample, "uncertain"])
            if r["spread"] is None or r["spread"] <= 0:
                issues.append([sample, "spread"])
        decisions[name] = {"pass": not issues, "issues": issues}
    return {
        "totals": rows,
        "groups": grouped,
        "calibration": calibrations,
        "checks": decisions,
        "passed": [k for k, v in decisions.items() if v["pass"]],
    }
