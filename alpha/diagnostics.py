"""Descriptive checks only. They may never alter signs, allocation or the gates."""

import numpy as np
import pandas as pd

from alpha.blend import SAMPLES
from alpha.common import guard
from alpha.validation import CONTROLS, weekly


def _mean(a):
    v = a.dropna().to_numpy(float)
    return float(v.mean()) if len(v) else None


def nonoverlap(weekly, h=20):
    """First available execution date then no overlapping open-to-open observations."""
    stats = {}
    for epoch in SAMPLES:
        frame = weekly[(weekly.epoch == epoch) & (weekly.horizon == h)]
        clocks = (
            frame[["signal", "execute", "end"]].drop_duplicates().sort_values("execute")
        )
        guard(clocks.signal.is_unique and clocks.execute.is_unique, "非重叠日历重复")
        keep = []
        stop = ""
        for signal, entry, end in clocks.itertuples(index=False, name=None):
            if entry >= stop:
                keep.append(signal)
                stop = end
        sample = frame[frame.signal.isin(keep)]
        stats[epoch] = {
            "signals": keep,
            "count": len(keep),
            "factors": {
                factor: {
                    "n": int(z.residual.count()),
                    "partial": _mean(z.residual),
                    "spread": _mean(z.spread),
                }
                for factor, z in sample.groupby("factor", sort=False)
            },
        }
    return stats


def minute_strict(frame, target, catalog, cfg):
    """Recompute on the exact-OHLC subset without claiming representative coverage."""
    selected = {k: v for k, v in catalog.items() if v["family"] == "minute"}
    good = frame.epoch.isin(SAMPLES) & frame._strict.fillna(False).astype(bool)
    x = frame.loc[good].reset_index(drop=True)
    y = target.loc[good].reset_index(drop=True)
    if not selected or not len(x) or not y[f"end{cfg['main']}"].ne("").any():
        return {}
    w = weekly(x, y, selected, dict(cfg, horizons=[cfg["main"]]))
    data = {}
    for epoch in SAMPLES:
        z = w[w.epoch == epoch]
        n = int((frame.epoch == epoch).sum())
        if not n:
            continue
        used = int((x.epoch == epoch).sum())
        data[epoch] = {
            "total": n,
            "strict": used,
            "fraction": used / n,
            "min_names": cfg["minimum_names"],
            "weeks": int(z.signal.nunique()),
            "factors": {
                factor: {
                    "raw": _mean(rows.ic),
                    "raw_n": int(rows.ic.count()),
                    "partial": _mean(rows.residual),
                    "partial_n": int(rows.residual.count()),
                    "spread": _mean(rows.spread),
                }
                for factor, rows in z.groupby("factor", sort=False)
            },
        }
    return data


def similarities(frame, catalog):
    """Average per-week Spearman correlations for comparable observations, not pooled prices."""
    out = {}
    names = list(catalog) + ["price"]
    signs = [c["direction"] for c in catalog.values()] + [1]
    for epoch in SAMPLES:
        part = frame.loc[frame.epoch == epoch]
        mats = []
        for _, week in part.groupby("signal", sort=True):
            x = week[names].mul(signs, axis=1)
            mats.append(
                x.corr(
                    method="spearman",
                    min_periods=max(100, int(np.ceil(0.8 * len(week)))),
                ).to_numpy()
            )
        stack = np.stack(mats)
        count = np.isfinite(stack).sum(0)
        mean = np.divide(
            np.nansum(stack, axis=0),
            count,
            where=count > 0,
            out=np.full(count.shape, np.nan),
        )
        out[epoch] = {}
        for i, key in enumerate(names[:-1]):
            values = mean[i].copy()
            values[i] = np.nan
            values[count[i] < 60] = np.nan
            match = None
            if np.isfinite(values).any():
                j = int(np.nanargmax(np.abs(values)))
                match = {
                    "factor": names[j],
                    "value": float(values[j]),
                    "weeks": int(count[i, j]),
                }
            out[epoch][key] = {
                "closest": match,
                "price": float(values[-1]) if np.isfinite(values[-1]) else None,
            }
    return out


def _direct(x, y, sectors, controls, minimum):
    """Independent dummy regression, including explicit indicator columns."""
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(controls).all(1)
    data = pd.DataFrame(controls).assign(x=x, y=y, sector=sectors).loc[valid]
    counts = data.sector.value_counts()
    data = data.loc[data.sector.map(counts) >= 3].copy()
    if len(data) < minimum:
        return np.nan
    dummies = pd.get_dummies(data.pop("sector"), dtype=float)
    ranked = data.rank(pct=True)
    design = np.column_stack((ranked.iloc[:, :-2], dummies))
    observed = ranked[["x", "y"]].to_numpy()
    deviation = observed - design @ np.linalg.pinv(design) @ observed
    if np.min(np.linalg.norm(deviation, axis=0)) < 1e-9:
        return np.nan
    return np.corrcoef(deviation.T)[0, 1]


def neutralization(frame, target, catalog, stats, cfg):
    """Check all factors at fixed dates including the first and last mature week."""
    h = cfg["main"]
    q = stats[(stats.horizon == h) & stats.epoch.isin(SAMPLES)]
    total, valid, max_error = 0, 0, 0.0
    dates = []
    for epoch in SAMPLES:
        days = q.loc[q.epoch == epoch, "signal"].unique()
        for i in sorted({0, len(days) // 3, 2 * len(days) // 3, len(days) - 1}):
            day = days[i]
            dates.append(day)
            ix = frame.signal.eq(day)
            subset = frame.loc[ix]
            expected = q[q.signal == day].set_index("factor").residual
            minimum = max(
                cfg["minimum_names"],
                int(np.ceil(cfg["minimum_coverage"] * len(subset))),
            )
            controls = subset[CONTROLS].to_numpy(float)
            y = target.loc[ix, f"y{h}"].to_numpy(float)
            for key, info in catalog.items():
                current = _direct(
                    subset[key].to_numpy(float) * info["direction"],
                    y,
                    subset.industry.to_numpy(),
                    controls,
                    minimum,
                )
                desired = expected[key]
                total += 1
                guard(
                    np.isfinite(current) == np.isfinite(desired),
                    "残差可用性不一致 " + key,
                )
                if np.isfinite(current):
                    valid += 1
                    max_error = max(max_error, abs(current - desired))
    guard(max_error < 1e-10 and valid > 0, "行业和风格调整的独立回归不一致")
    return {
        "checked": total,
        "defined": valid,
        "max_abs_error": float(max_error),
        "dates": dates,
    }


def leaves(tree):
    if isinstance(tree, str):
        return {tree}
    return set().union(*(leaves(t) for t in tree[1:]))


def extra_controls(frame, target, catalog, cfg):
    """Post-training diagnostic. Control for each formula's own inputs on identical rows.
    This is never a second attempt to pass, or an input to the portfolio mixer.
    """
    from alpha import training
    from alpha.common import read
    from alpha.validation import cross

    h = cfg["main"]
    selected = read(training.SEARCH)["selected"]
    answer = {}
    for r in selected:
        key = r["id"]
        original = sorted(leaves(r["tree"]))
        columns = CONTROLS + sorted(set(original) - set(CONTROLS))
        values = frame[key].to_numpy(dtype=float) * r["direction"]
        y = target[f"y{h}"].to_numpy(dtype=float)
        ind = frame.industry.to_numpy(str)
        controls = frame[columns].to_numpy(float)
        eligible = np.isfinite(controls).all(axis=1)
        series = {"leaves": original}
        guard(catalog[key]["direction"] == r["direction"], "组合方向不符")
        for epoch in SAMPLES:
            take = np.flatnonzero((frame.epoch == epoch) & target[f"end{h}"].ne(""))
            weeks = frame.iloc[take].groupby("signal", sort=True).indices
            base, extra = [], []
            for locations in weeks.values():
                ix = take[locations]
                x = np.where(eligible[ix], values[ix], np.nan)[:, None]

                ordinary = cross(x, y[ix], ind[ix], controls[ix, : len(CONTROLS)], cfg)[
                    "residual"
                ][0]
                conditioned = cross(x, y[ix], ind[ix], controls[ix], cfg)["residual"][0]
                if np.isfinite(ordinary + conditioned):
                    base.append(ordinary)
                    extra.append(conditioned)
            series[epoch] = {
                "matched": len(base),
                "weeks": len(weeks),
                "baseline": float(np.mean(base)) if base else None,
                "adjusted": float(np.mean(extra)) if extra else None,
            }
        answer[key] = series
    return answer


def supplemental(frame, target, catalog, stats, cfg):
    return {
        "nonoverlap": nonoverlap(stats, cfg["main"]),
        "formula_inputs": extra_controls(frame, target, catalog, cfg),
        "strict": minute_strict(frame, target, catalog, cfg),
        "similar": similarities(frame, catalog),
        "regression": neutralization(frame, target, catalog, stats, cfg),
    }
