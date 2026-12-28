"""Independent tabular reconstruction of the frozen fallback and weighting rules."""

from math import ceil

import numpy as np
import pandas as pd

from alpha.blend import SAMPLES
from alpha.common import guard
from alpha.panel import META


def _aligned(left, right, keys, fields):
    a = left.set_index(keys, verify_integrity=True).sort_index()
    b = right.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(
        a[fields], b[fields], check_dtype=False, check_exact=True
    )


def audit(features, catalog, cfg, mixed, decisions, solos, logs):
    """Recompute from feature values only, with pandas ranks instead of SciPy."""
    ids = sorted(k for k, v in catalog.items() if v["family"] != "base")
    group = [*cfg["families"]]
    x = features[features.epoch.isin(SAMPLES)].reset_index(drop=True)
    z = mixed[mixed.signal.isin(x.signal)].reset_index(drop=True)
    for src in (solos, z):
        guard(x[META].equals(src[META]), "复查时股票池或基线不同")
    day = x.signal
    size = day.groupby(day).transform("size")
    reference = (x.price.groupby(day).rank(method="average") - 0.5) / size
    vals = x[ids].astype(float) * [catalog[k]["direction"] for k in ids]
    ranks = vals.groupby(day).rank(method="average")
    n = vals.groupby(day).transform("count")
    eligible = n.div(size, axis=0) >= cfg["minimum_coverage"]
    ranks = ((ranks - 0.5) / n.where(n > 0)).where(eligible)
    w = cfg["extra"]
    expected = ranks.sub(reference, axis=0).fillna(0).mul(w).add(reference, axis=0)
    arms = [f"extra{i + 1:02}" for i in range(len(ids))]
    np.testing.assert_allclose(solos[arms], expected, atol=2e-15, rtol=0)
    per_week = ranks.groupby(day).count()
    report = per_week.reset_index().melt(
        id_vars="signal", var_name="factor", value_name="used"
    )
    report["active"] = report.used.gt(0)
    report["arm"] = report.factor.map(dict(zip(ids, arms, strict=True)))
    report["rows"] = report.signal.map(day.value_counts())
    report["epoch"] = report.signal.map(x.groupby("signal").epoch.first())
    _aligned(
        logs, report, ["signal", "factor"], ["epoch", "arm", "rows", "active", "used"]
    )
    diff = np.abs(solos[arms].to_numpy() - expected.to_numpy())
    largest = float(diff.max())
    checks = []
    recomputed = pd.DataFrame(index=x.index)
    for arm, family in cfg["families"].items():
        members = [k for k in ids if catalog[k]["family"] == family]
        part = ranks[members]
        enough = (
            part.notna().sum(axis=1).ge(ceil(len(members) * cfg["min_factor_fraction"]))
        )
        use = enough & enough.groupby(day).transform("mean").ge(cfg["minimum_coverage"])
        recomputed[arm] = (1 - w) * reference + w * part.mean(axis=1).where(
            use, reference
        )
        np.testing.assert_array_equal(z.loc[~use, arm], reference.loc[~use])
        snapshot = (
            x[["epoch", "signal", "execute"]]
            .drop_duplicates("signal")
            .set_index("signal")
        )
        snapshot["arm"] = arm
        snapshot["registered_factors"] = len(members)
        snapshot["observed_factors"] = (
            eligible[members].groupby(day).first().sum(axis=1)
        )
        snapshot["rows"] = day.value_counts()
        snapshot["used"] = use.groupby(day).sum()
        snapshot["active"] = snapshot.used.gt(0)
        snapshot["fallback"] = snapshot.rows - snapshot.used
        snapshot["changed_rank"] = (
            (z[arm].groupby(day).rank() != reference.groupby(day).rank())
            .groupby(day)
            .sum()
        )
        guard(
            snapshot.loc[~snapshot.active, "changed_rank"].eq(0).all(),
            "未使用的分组干扰基线名次",
        )
        checks.append(snapshot.reset_index())
    recomputed["all_mix"] = recomputed[group].mean(axis=1)
    values = z[[*group, "all_mix"]].to_numpy()
    np.testing.assert_allclose(values, recomputed, atol=2e-15, rtol=0)
    largest = max(largest, float(np.max(np.abs(values - recomputed.to_numpy()))))
    data = pd.concat(checks, ignore_index=True).sort_values(
        ["signal", "arm"], ignore_index=True
    )
    _aligned(
        decisions[decisions.epoch.isin(SAMPLES)],
        data,
        ["signal", "arm"],
        [
            "epoch",
            "rows",
            "active",
            "used",
            "fallback",
            "registered_factors",
            "observed_factors",
        ],
    )
    return data, {
        "input_rows": len(x),
        "weeks": int(day.nunique()),
        "single_checks": int(diff.size),
        "blend_checks": int(values.size),
        "max_error": largest,
        "inactive_weeks": int((~data.active).sum()),
        "changed_when_inactive": int(data.loc[~data.active, "changed_rank"].sum()),
    }
