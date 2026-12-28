"""Expanding-window earnings model in CNY. No prices, document labels, target-period revisions or LLM features."""

from collections import defaultdict
from datetime import date, timedelta
from statistics import median

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from reconcile import checked
from surprise import SEASONS, day, fingerprint
from surprise.database import query
from surprise.sources import member
from universe import Universe

BILLION = 100_000_000_000  # fen
MIN_SCALE = 10_000_000_000  # 100m yuan
MIN_ROWS = 120
SETTINGS = {
    "loss": "absolute_error",
    "max_iter": 60,
    "learning_rate": 0.055,
    "max_leaf_nodes": 9,
    "min_samples_leaf": 30,
    "l2_regularization": 1.5,
    "early_stopping": False,
    "random_state": 19,
}


def prior_day(text):
    return (date.fromisoformat(day(text)) - timedelta(days=1)).isoformat()


def quarter_start(text):
    return text[:4] + "-" + f"{1 + 3 * ((int(text[5:7]) - 1) // 3):02d}-01"


def elapsed(a, b):
    return (int(a[:4]) - int(b[:4])) * 4 + (int(a[5:7]) - int(b[5:7])) // 3


def features(history, period, cutoff):
    """The caller passes the exclusive cutoff. Pending revisions are deliberately absent."""
    available = sorted(
        [
            r
            for r in history
            if r["kind"] == "actual"
            and r["period"] < period
            and r["known_day"]
            and r["known_day"] < cutoff
            and r["low"] is not None
        ],
        key=lambda x: x["period"],
        reverse=True,
    )
    if len(available) < 4:
        return None
    comparable = [r for r in available if r["period"][5:] == period[5:]]
    if not comparable or elapsed(period, comparable[0]["period"]) > 16:
        return None
    recent = available[:8]
    reference = comparable[0]
    base = reference["low"]
    scale = max(abs(base), int(median(abs(r["low"]) for r in recent)), MIN_SCALE)
    change = []
    growth = []
    idx = {r["period"]: r for r in available}
    for r in recent:
        prev = idx.get(str(int(r["period"][:4]) - 1) + r["period"][4:])
        if prev:
            change.append((r["low"] - prev["low"]) / scale)
            if prev["revenue"] and prev["revenue"] > 0 and r["revenue"] is not None:
                growth.append(r["revenue"] / prev["revenue"] - 1)

    def profitability(r):
        return r["low"] / r["revenue"] if r["revenue"] and r["revenue"] > 0 else 0.0

    vector = [
        SEASONS.index(period[5:]) + 1,
        elapsed(period, reference["period"]),
        elapsed(period, recent[0]["period"]),
        np.log(scale / BILLION),
        base / scale,
        profitability(reference),
        (base - comparable[1]["low"]) / scale if len(comparable) > 1 else 0.0,
        float(len(comparable) > 1),
        recent[0]["low"] / scale,
        profitability(recent[0]),
        median(profitability(r) for r in recent),
        median(change[:4] or [0.0]),
        (change or [0.0])[0],
        median(growth[:4] or [0.0]),
        (growth or [0.0])[0],
        np.std([x["low"] / scale for x in recent]),
        sum(r["low"] < 0 for r in recent) / len(recent),
    ]
    return {
        "x": [float(np.clip(v, -20.0, 20.0)) for v in vector],
        "base": base,
        "base_period": reference["period"],
        "scale": scale,
        "latest_data": max(r["known_day"] for r in available),
        "n_history": len(available),
        "recent_period": recent[0]["period"],
    }


def train_model(samples, cut):
    eligible = [
        r for r in samples if r["label_day"] and r["label_day"] < cut and r["cut"] < cut
    ]
    if len(eligible) < MIN_ROWS:
        return None, None
    checked(
        max(r["latest_data"] for r in eligible) < cut
        and all(
            r["latest_data"] < r["cut"] and r["period"] < cut and r["label_day"] < cut
            for r in eligible
        ),
        "特征或训练目标越过时点",
    )
    model = HistGradientBoostingRegressor(**SETTINGS)
    model.fit(
        np.asarray([r["x"] for r in eligible]),
        np.asarray([(r["actual"] - r["base"]) / r["scale"] for r in eligible]),
    )
    audit = {
        "train_cutoff": prior_day(cut),
        "train_n": len(eligible),
        "last_label": max(r["label_day"] for r in eligible),
        "training_sha": fingerprint(
            [
                (r["code"], r["period"], r["cut"], r["actual"], r["label_day"], r["x"])
                for r in eligible
            ]
        ),
    }
    return model, audit


def errors(samples):
    """Paired errors against one common, revenue-independent naive baseline."""
    if not samples:
        return {"n": 0}
    stats = {"n": len(samples)}
    for field in ("base", "estimate"):
        diffs = [abs(r[field] - r["actual"]) for r in samples]
        scaled = [d / r["scale"] for r, d in zip(samples, diffs, strict=True)]
        stats[field + "_median_yi"] = round(float(median(diffs)) / 1e10, 4)
        stats[field + "_mean_yi"] = round(sum(diffs) / len(diffs) / 1e10, 4)
        stats[field + "_scaled"] = round(float(median(scaled)), 6)
    stats["wins"] = sum(
        abs(r["estimate"] - r["actual"]) < abs(r["base"] - r["actual"]) for r in samples
    )
    stats["ties"] = sum(
        abs(r["estimate"] - r["actual"]) == abs(r["base"] - r["actual"])
        for r in samples
    )
    return stats


def estimate(db, snapshot_day, *, target=None, received=None):
    """Pass a target and the physical receipt ceiling to replay a prospective forecast."""
    ceiling = received or "9999-12-31"
    facts = query(
        db,
        "SELECT * FROM financial WHERE observed<=? ORDER BY period,code,kind",
        (ceiling,),
    )
    docs = query(
        db,
        "SELECT * FROM filings WHERE observed<=? AND kind IN ('forecast','flash','correction','flash_correction')",
        (ceiling,),
    )
    universe = Universe()
    known = defaultdict(list)
    prior_release = {}
    labels = {}
    for row in docs + facts:
        if not row["period"] or row["date"] > snapshot_day:
            continue
        key = row["code"], row["period"]
        if row["kind"] == "actual":
            known[row["code"]].append(row)
            if row["known_day"] and row["known_day"] <= snapshot_day:
                labels[key] = row
        else:
            prior_release[key] = min(prior_release.get(key, row["date"]), row["date"])
    train = []
    forecast = defaultdict(list)
    periods = sorted(
        {
            r["period"]
            for r in facts
            if r["kind"] == "actual" and r["period"] >= "2019-01-01"
        }
    )
    if target is not None:
        checked(
            received and quarter_start(target) <= snapshot_day <= target,
            "封存日期与目标季度不符",
        )
        periods = sorted(set(periods) | {target})
    for p in periods:
        start = quarter_start(p)
        for code, history in sorted(known.items()):
            key = code, p
            cut = min(start, prior_release.get(key, start))
            if not member(universe, code, cut):
                continue
            feat = features(history, p, cut)
            if not feat:
                continue
            label = labels.get(key, {})
            sample = dict(
                code=code,
                period=p,
                cut=cut,
                actual=label.get("low"),
                label_day=label.get("known_day"),
                **feat,
            )
            train.append(sample)
            if p == target or (target is None and p >= "2021-01-01"):
                forecast[quarter_start(cut)].append(sample)
    results = {}
    audits = []
    with threadpool_limits(limits=1):
        for cut, rows in sorted(forecast.items()):
            model, audit = train_model(train, cut)
            if model is None:
                continue
            audits.append(audit)
            y = model.predict(np.asarray([r["x"] for r in rows]))
            for r, delta in zip(rows, y, strict=True):
                checked(
                    r["latest_data"] < r["cut"]
                    and cut <= r["cut"]
                    and np.isfinite(delta),
                    "计算日期或数值非法",
                )
                value = r["base"] + round(float(delta) * r["scale"])
                results[r["code"], r["period"]] = {
                    k: v for k, v in r.items() if k != "x"
                } | {
                    "estimate": value,
                    "train_cutoff": audit["train_cutoff"],
                    "train_n": audit["train_n"],
                    "last_label": audit["last_label"],
                }
    mature = [r for r in results.values() if r["actual"] is not None]
    by_year = {
        yr: errors([r for r in mature if r["period"].startswith(yr)])
        for yr in sorted({r["period"][:4] for r in mature})
    }
    return results, {
        "audits": audits,
        "metrics": errors(mature),
        "by_year": by_year,
        "predictions": len(results),
        "parameters": SETTINGS,
    }
