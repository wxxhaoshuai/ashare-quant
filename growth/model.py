"""Weekly cross-sections and walk-forward models. Fit only after the last label's endpoint."""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import div, weekly_indices
from growth import CACHE, FIRST, LAST
from growth.design import RECORD, design, load
from growth.inputs import MANIFEST, VALUES
from ingest import ROOT, sha, write_json
from reconcile import checked
from signals import fit_model, load_features, training_indices
from universe import blocked

MODELS = ("price", "rich", "tail")
EXTRA_COLS = [
    "ep",
    "bp",
    "sp",
    "cfp",
    "quality_proxy",
    "turn_20",
    "turn_ratio",
    "low_side",
    "near_high",
    "trend",
    "medium",
    "strength",
    "reversal",
    "risk",
    "ret_120",
]
SCORE_NAMES = ["base", "price", "rich", "leader", "quality", "tail", "fusion"]


def value_panels(p, data):
    """Only lagged valuation snapshots are used. No filling from newer records."""
    t, j = data.date.map(p.t).to_numpy(), data.code.map(p.j).to_numpy()
    checked(not data.duplicated(["code", "date"]).any() and data.date.max() <= LAST, "value keys")
    panels = {}
    for key in VALUES:
        a = np.full(p.c.shape, np.nan)
        a[t, j] = data[key].to_numpy()
        panels[key] = a
    return panels


def percentile(frame, col, ascending=True, neutral=0.5):
    return frame.groupby("t", sort=False)[col].rank(pct=True, ascending=ascending).fillna(neutral)


def extras(p, x, panels, lag):
    """Everything needed by ranking or risk, with no forward price inputs."""
    t, j = x.t.to_numpy(), x.j.to_numpy()
    checked(lag > 0 and t.min() >= max(120, lag), "insufficient causal features")

    def at_lag(key):
        return panels[key][t - lag, j]

    z = x[["t", "j"]].copy()
    pe, pb = at_lag("peTTM"), at_lag("pbMRQ")
    z["ep"] = div(1, pe)
    z["bp"] = div(1, pb)
    z["sp"] = div(1, at_lag("psTTM"))
    z["cfp"] = div(1, at_lag("pcfNcfTTM"))
    z["quality_proxy"] = np.where(pb > 0, div(pb, pe), np.nan)
    # Missing turnover for a halt is left missing, not interpreted as a tradable zero.
    turn = pd.DataFrame(panels["turn"])
    z["turn_20"] = turn.rolling(20, min_periods=18).mean().to_numpy()[t, j]
    prior = turn.rolling(60, min_periods=58).mean().to_numpy()[t, j]
    z["turn_ratio"] = div(turn.rolling(5, min_periods=4).mean().to_numpy()[t, j], prior)
    close = p.c * p.factor
    data = []
    for s in range(0, len(x), 4096):
        ids = (t[s : s + 4096, None] + np.arange(-120, 1), j[s : s + 4096, None])
        a = close[ids]
        checked((a > 0).all(), "bad current candidate price history")
        r = a[:, -60:] / a[:, -61:-1] - 1
        data.append(
            np.column_stack(
                [
                    np.sqrt(np.square(r.clip(max=0)).mean(axis=1)),
                    a[:, -1] / a[:, -120:].max(axis=1),
                    a[:, -1] / a[:, -60:].mean(axis=1) - 1,
                    a[:, -6] / a[:, -1] - 1,
                    a[:, -1] / a[:, 0] - 1,
                ]
            )
        )
    z[["low_side", "near_high", "trend", "reversal", "ret_120"]] = np.vstack(data)
    z["strength"], z["medium"], z["risk"] = x.momentum, x.medium, x.volatility
    z["base"] = 0.60 * percentile(z, "risk", False) + 0.40 * percentile(z, "medium")
    z["leader"] = (
        0.35 * percentile(z, "medium")
        + 0.25 * percentile(z, "strength")
        + 0.20 * percentile(z, "near_high")
        + 0.20 * percentile(z, "low_side", False)
    )
    # Unreported/invalid valuations receive no credit in the hand-built quality rule.
    z["quality"] = (
        0.30 * percentile(z, "ep", neutral=0.0)
        + 0.25 * percentile(z, "quality_proxy", neutral=0.0)
        + 0.20 * percentile(z, "turn_20", False)
        + 0.15 * percentile(z, "medium")
        + 0.10 * percentile(z, "low_side", False)
    )
    return z


def build_labels(p, x, cfg):
    """Return and path labels live outside X. All endpoint checks use only the label interval."""
    t, j = x.t.to_numpy(), x.j.to_numpy()
    result = x[["t", "j"]].copy()
    for name, horizon in [("rank", cfg["ranking_horizon"]), ("tail", cfg["tail_horizon"])]:
        end = t + horizon + 1
        ok = end < len(p.days)
        loc = np.flatnonzero(ok)
        valid = p.open_active[t[loc] + 1, j[loc]] & p.open_active[end[loc], j[loc]]
        loc = loc[valid]
        entry = p.adj_open[t[loc] + 1, j[loc]]
        exit_px = p.adj_open[end[loc], j[loc]]
        checked((entry > 0).all() and (exit_px > 0).all(), "invalid training open")
        outcome = np.full(len(t), np.nan)
        outcome[loc] = exit_px / entry - 1
        result[name + "_end"] = end
        if name == "rank":
            result["gain"] = outcome
            result["rank_label"] = result.groupby("t", sort=False).gain.rank(pct=True) - 0.5
            continue
        # Include the initial open, each known close, and the endpoint open.
        dd = np.full(len(t), np.nan)
        for s in range(0, len(loc), 4096):
            part = slice(s, s + 4096)
            ids = loc[part]
            idx = (t[ids, None] + np.arange(1, horizon + 1), j[ids, None])
            path = np.column_stack([entry[part], p.c[idx] * p.factor[idx] / 100, exit_px[part]])
            good = (path > 0).all(axis=1)
            outcome[ids[~good]] = np.nan
            path = path[good]
            dd[ids[good]] = (1 - path / np.maximum.accumulate(path, axis=1)).max(axis=1)
        result["gain_long"] = outcome
        result["dd_long"] = dd
        rank = result.groupby("t", sort=False).gain_long.rank(pct=True).to_numpy()
        high = (
            (outcome >= cfg["high_gain"]) & (rank >= cfg["high_rank"]) & (dd <= cfg["high_path_limit"])
        )
        low = (outcome <= cfg["low_gain"]) | (dd >= cfg["tail_drawdown"])
        sign = high.astype(float) - low.astype(float)
        result["tail_label"] = np.where(np.isfinite(outcome), sign, np.nan)
    return result


def score_times(m):
    return [
        t
        for t in weekly_indices(m.days)
        if FIRST <= m.days[t + 1] <= LAST and not (blocked(m.days[t]) or blocked(m.days[t + 1]))
    ]


def fit_schedule(signal, ends, y, dates, refit, train_weeks):
    for i in range(0, len(dates), refit):
        week = dates[i : i + refit]
        cutoff = week[0]
        train = training_indices(cutoff, signal, ends, y, train_weeks)
        test = np.flatnonzero(np.isin(signal, week))
        checked(
            len(train) > 0
            and len(test) > 0
            and ends[train].max() <= cutoff <= signal[test].min()
            and signal[train].max() < cutoff
            and np.isfinite(y[train]).all(),
            "training crossed cutoff",
        )
        yield cutoff, train, test


def risk_indicators(m, z, cfg):
    idx = m.index["000300"]
    vol = idx.pct_change(fill_method=None).rolling(cfg["vol_days"]).std() * np.sqrt(
        cfg["annual_sessions"]
    )
    positive = idx >= idx.rolling(cfg["index_days"]).mean()
    breadth = (z.trend >= 0).groupby(z.t, sort=False).mean()
    r = {}
    for t in score_times(m):
        d = m.days[t]
        checked(np.isfinite(vol[d]) and 0 <= breadth[t] <= 1, "bad risk inputs")
        r[t] = dict(strong=bool(positive[d]), breadth=float(breadth[t]), index_vol=float(vol[d]))
    return r


def score_key():
    import lightgbm as lgb

    return hashlib.sha256(
        (
            "|".join(
                [
                    sha(RECORD),
                    sha(MANIFEST),
                    sha(Path(__file__)),
                    sha(ROOT / "signals.py"),
                    lgb.__version__,
                ]
            )
        ).encode()
    ).hexdigest()


def inputs(m, cfg):
    meta, x, _ = load_features(m)
    p = m.panel
    checked(
        x.index.equals(pd.RangeIndex(len(x)))
        and x.t.is_monotonic_increasing
        and not x.duplicated(["t", "j"]).any(),
        "unrecognized rows",
    )
    val = pd.read_parquet(CACHE / "values.parquet")
    extra = extras(p, x, value_panels(p, val), cfg["fitting"]["valuation_lag_sessions"])
    features = x[meta["columns"]].to_numpy(dtype=np.float32, copy=True)
    added = extra.groupby("t", sort=False)[EXTRA_COLS].rank(pct=True).to_numpy(dtype=np.float32)
    merged = np.column_stack([features, added])
    checked(features.shape[1] == 158 and not np.isinf(merged).any(), "model input features")
    labels = build_labels(p, x, cfg["fitting"])
    checked(extra[["t", "j"]].equals(labels[["t", "j"]]), "mismatched label keys")
    return extra, labels, features, merged


def compute(m, folder, keep_models=True):
    import lightgbm as lgb

    started = time.monotonic()
    cfg = design()
    fit_cfg = cfg["fitting"]
    z, labels, pure, wide = inputs(m, cfg)
    signal = z.t.to_numpy()
    dates = score_times(m)
    checked(sorted(t for t in z.t.unique() if t >= dates[0]) == dates, "missing expected signal")
    parameters = {**m.cfg["model"], "train_weeks": fit_cfg["train_weeks"]}
    logs = []
    folder.mkdir(parents=True, exist_ok=True)
    if keep_models:
        (folder / "models").mkdir(exist_ok=True)
    for name in MODELS:
        label = "tail" if name == "tail" else "rank"
        feats = pure if name == "price" else wide
        y, ends = labels[label + "_label"].to_numpy(), labels[label + "_end"].to_numpy()
        scores = np.full(len(z), np.nan)
        schedule = fit_schedule(signal, ends, y, dates, fit_cfg["refit_weeks"], fit_cfg["train_weeks"])
        for i, (cut, train, test) in enumerate(schedule, 1):
            checked(len(train) > 10000 and not np.isfinite(scores[test]).any(), "bad training fold")
            score, model = fit_model(feats, y, train, test, parameters)
            scores[test] = score
            stamp = m.days[cut]
            model_name = f"{name}-{stamp}.txt"
            data = model.model_to_string().encode()
            if keep_models:
                (folder / "models" / model_name).write_bytes(data)
            logs.append(
                dict(
                    arm=name,
                    start=stamp,
                    cutoff=stamp + "T" + m.cfg["cutoff"],
                    observed=m.days[int(ends[train].max())],
                    n_train=len(train),
                    n_score=len(test),
                    end=m.days[int(signal[test].max())],
                    n_features=feats.shape[1],
                    first_train=m.days[int(signal[train].min())],
                    last_train=m.days[int(signal[train].max())],
                    name=model_name,
                    sha256=hashlib.sha256(data).hexdigest(),
                )
            )
            if i in (1, 25, 50, 75, 100):
                print(name, i, stamp, "elapsed", round(time.monotonic() - started, 1), flush=True)
        z[name] = scores
    z = z.loc[z.t >= dates[0]].copy()
    z["fusion"] = (
        0.35 * percentile(z, "rich")
        + 0.35 * percentile(z, "tail")
        + 0.15 * percentile(z, "leader")
        + 0.15 * percentile(z, "quality")
    )
    z["code"] = m.panel.codes[z.j.to_numpy()]
    z["signal"] = np.asarray(m.days)[z.t.to_numpy()]
    z["execute"] = np.asarray(m.days)[z.t.to_numpy() + 1]
    industries = {d: m.industry(d) for d in z.signal.unique()}
    z["industry"] = [industries[d].get(c, "") for d, c in zip(z.signal, z.code, strict=True)]
    indicators = risk_indicators(m, z, cfg["exposure"])
    for field in ("strong", "breadth", "index_vol"):
        z[field] = z.t.map({t: v[field] for t, v in indicators.items()})
    scores = z[
        [
            "t",
            "j",
            "code",
            "signal",
            "execute",
            "industry",
            "strong",
            "breadth",
            "index_vol",
            *SCORE_NAMES,
        ]
    ].reset_index(drop=True)
    checked(np.isfinite(scores[SCORE_NAMES]).all().all() and len(scores) == len(z), "non-finite rank")
    scores.to_parquet(folder / "scores.parquet", index=False, compression="zstd")
    labels.to_parquet(folder / "training_outcomes.parquet", index=False, compression="zstd")
    info = dict(
        key=score_key(),
        weeks=len(dates),
        rows=len(z),
        first=scores.execute.iloc[0],
        last=scores.execute.iloc[-1],
        unknown_industries=int(z.industry.eq("").sum()),
        missing_values=z[EXTRA_COLS].isna().sum().to_dict(),
        model_fits=len(logs),
        fits=logs,
        lightgbm=lgb.__version__,
        observed_labels=labels[["rank_label", "tail_label"]].count().to_dict(),
        files={
            f.name: sha(f) for f in [folder / "scores.parquet", folder / "training_outcomes.parquet"]
        },
    )
    write_json(folder / "scoring.json", info)
    return scores


def read_scores(m, folder, models=True):
    info = load(folder / "scoring.json")
    cfg = design()["fitting"]
    checked(info["key"] == score_key(), "model or research inputs changed")
    for name, h in info["files"].items():
        checked(sha(folder / name) == h, "changed score or outcome")
    z = pd.read_parquet(folder / "scores.parquet")
    s = np.asarray(m.days)
    checked(
        z.signal.eq(s[z.t]).all()
        and z.execute.eq(s[z.t + 1]).all()
        and (z.code == m.panel.codes[z.j]).all()
        and not z.duplicated(["code", "t"]).any()
        and z.t.unique().tolist() == score_times(m)
        and np.isfinite(z[SCORE_NAMES]).all().all(),
        "invalid growth score rows",
    )
    expected = {(arm, d) for arm in MODELS for d in z.signal.unique()[:: cfg["refit_weeks"]]}
    for r in info["fits"]:
        checked(
            (r["arm"], r["start"]) in expected
            and r["first_train"] <= r["last_train"] < r["observed"] <= r["start"] <= r["end"] <= LAST,
            "future outcome or duplicate fit",
        )
        expected.remove((r["arm"], r["start"]))
        if models:
            checked(sha(folder / "models" / r["name"]) == r["sha256"], "stored model changed")
    checked(not expected, "missing fit")
    return z
