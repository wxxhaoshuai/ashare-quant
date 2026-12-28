"""Walk-forward probability diagnostic. This module is never imported by the position rule."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from reconcile import checked

FIELDS = ("gap", "change", "breadth", "drop", "vol")


def outcomes(rows, prices, cfg):
    """Finish the entire horizon before admitting a label, even on an early hit."""
    checked(prices.index.is_unique and prices.index.is_monotonic_increasing, "invalid index dates")
    values = prices.to_numpy()
    checked(np.isfinite(values).all() and (values > 0).all(), "invalid index close")
    ends, events, returns = [], [], []
    for r in rows:
        i = prices.index.get_loc(r["signal"])
        j = i + cfg["days"]
        checked(values[i] == r["level"], "benchmark mismatch")
        if j >= len(prices):
            ends.append(None)
            events.append(None)
            returns.append(None)
        else:
            ends.append(prices.index[j])
            events.append(
                int(round(float(1 - values[i + 1 : j + 1].min() / values[i]), 12) >= cfg["loss"])
            )
            returns.append(float(values[j] / values[i] - 1))
    return ends, events, returns


def estimates(rows, prices, cfg):
    """At each close, fit a new scaler and logistic model on matured dates only."""
    ends, events, future = outcomes(rows, prices, cfg)
    x = np.asarray([[r[f] for f in FIELDS] for r in rows], dtype=float)
    checked(
        np.isfinite(x).all() and all(a["signal"] < b["signal"] for a, b in zip(rows, rows[1:])),
        "unordered or incomplete features",
    )
    result = []
    n = 0
    for i, r in enumerate(rows):
        day = r["signal"]
        while n < i and ends[n] is not None and ends[n] <= day:
            n += 1
        result.append(
            dict(
                signal=day,
                end=ends[i],
                event=events[i],
                forward=future[i],
                trained=n,
                through=ends[n - 1] if n else None,
                prediction=None,
                naive=None,
            )
        )
        if n < cfg["min_weeks"]:
            continue
        y = np.asarray(events[:n], dtype=int)
        if np.bincount(y, minlength=2).min() < cfg["min_class"]:
            continue
        scale = StandardScaler().fit(x[:n])
        fit = LogisticRegression(alpha=cfg["alpha"], max_iter=300, tol=1e-8, solver="lbfgs")
        fit.fit(scale.transform(x[:n]), y)
        checked(fit.n_iter_[0] < fit.max_iter and ends[n - 1] <= day, "invalid risk fit")
        prob = float(fit.predict_proba(scale.transform(x[i : i + 1]))[0, 1])
        result[-1].update(prediction=round(prob, 10), naive=float(y.mean()))
    return result


def scores(records):
    tests = [r for r in records if r["prediction"] is not None and r["event"] is not None]
    disjoint = []
    for r in tests:
        if not disjoint or r["signal"] >= disjoint[-1]["end"]:
            disjoint.append(r)

    def score(data):
        if not data:
            return dict(n=0, baseline=None, model=None, events=0, first=None, last=None)

        def error(key):
            return float(np.mean([(r[key] - r["event"]) ** 2 for r in data]))

        return dict(
            n=len(data),
            first=data[0]["signal"],
            last=data[-1]["signal"],
            events=sum(r["event"] for r in data),
            model=error("prediction"),
            baseline=error("naive"),
        )

    return dict(all=score(tests), disjoint=score(disjoint))
