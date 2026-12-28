"""Weekly point-in-time decisions. Outcomes are delayed events, never feature columns."""

from datetime import date
from math import ceil

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import rankdata

from adapt import ARMS, EXPERTS, KEYS, PLAN, STATES
from alpha.common import guard, read
from alpha.panel import FUTURE
from backtest import select
from flow.accounts import FIELDS
from forward.strategy import choose
from p0 import R1

META = [*FIELDS, "sample"]
METRICS = ["gap", "change", "breadth", "drop", "vol"]
EQUAL = np.ones(4) / 4


def targets():
    z = pd.read_parquet(R1 / "labels.parquet")
    cols = ["signal", "code", "epoch", "end5", "reject5", "observed5", "y5"]
    return z.loc[z.epoch.ne("snapshot"), cols].reset_index(drop=True)


def regime(state, gap, change, breadth, drop, vol):
    guard(
        state in ("rise", "mixed", "stress", "fall")
        and np.isfinite([gap, change, breadth, drop, vol]).all()
        and 0 <= breadth <= 1
        and 0 <= drop < 1
        and vol >= 0
        and min(gap, change) > -1,
        "行情指标缺失或异常",
    )
    below = round(float(gap), 12) < 0
    rebound = round(float(change), 12) > 0 and round(float(breadth), 12) >= 0.4
    if state in ("mixed", "stress") and below and rebound:
        return "repair"
    return state


def _validate(data, labels):
    guard(
        data.columns.is_unique
        and not set(data).intersection(FUTURE)
        and not data.duplicated(KEYS).any()
        and data.signal.is_monotonic_increasing
        and np.isfinite(data[list(EXPERTS) + METRICS]).all().all()
        and data["sample"].isin(["dev", "recent", "snapshot"]).all(),
        "信号重复、缺失、带有未来值或顺序错误",
    )
    hist = data.loc[data["sample"].ne("snapshot")]
    snaps = data.loc[data["sample"].eq("snapshot")]
    guard(
        labels.columns.is_unique
        and hist[KEYS].reset_index(drop=True).equals(labels[KEYS])
        and hist.signal.lt(hist.execute).all()
        and (
            snaps.empty
            or (
                snaps.execute.eq("").all()
                and snaps.signal.nunique() == 1
                and snaps.signal.min() > hist.signal.max()
            )
        )
        and hist.index.equals(pd.RangeIndex(len(hist)))
        and ((labels.end5 > hist.execute) | labels.end5.eq("")).all()
        and labels.loc[labels.end5.eq(""), "y5"].isna().all()
        and labels.loc[labels.reject5.ne(""), "y5"].isna().all()
        and not np.isinf(labels.y5).any()
        and (labels.y5.dropna() > -1).all(),
        "信号与未来观测的时钟、范围或顺序冲突",
    )
    for day in sorted(set(labels.end5) - {""}):
        guard(date.fromisoformat(day).isoformat() == day, "日期不规范")


def outcome(events, ix, styles, name, when, policy):
    ends = events.end5.to_numpy()[ix]
    guard((ends == ends[0]).all(), "同周标签时点不同")
    raw = events.y5.to_numpy()[ix]
    mask = np.isfinite(raw)
    valid = int(mask.sum())
    if not ends[0] or valid < ceil(len(ix) * policy["min_coverage"]):
        return None
    ranks = rankdata(np.column_stack((styles[mask], raw[mask])), axis=0)
    ic = np.corrcoef(ranks.T)[:-1, -1]
    guard(np.isfinite(ic).all() and (np.abs(ic) <= 1 + 1e-12).all(), "相关系数无效")
    return {
        "signal": when,
        "end": ends[0],
        "state": name,
        "n": valid,
        **dict(zip(EXPERTS, ic, strict=True)),
    }


def fit(events, day, state, cfg):
    # The ledger never supplies an equity value or winning period to this layer.
    old = [r for r in events if r["end"] < day][-cfg["lookback"] :]
    matches = [r for r in old if r["state"] == state]
    ends = [r["end"] for r in old]
    guard(ends == sorted(set(ends)) and state in STATES, "训练端点重复或状态异常")
    pooled = conditional = EQUAL
    enabled = len(old) >= cfg["minimum"]
    if enabled:

        def weights(ic):
            guard(
                np.isfinite(ic).all() and np.max(np.abs(ic)) <= 1 + 1e-12,
                "训练分数越界",
            )
            return EQUAL * cfg["equal_floor"] + (1 - cfg["equal_floor"]) * softmax(
                cfg["gain"] * ic
            )

        avg = np.asarray([np.mean([r[k] for r in old]) for k in EXPERTS])
        sums = np.asarray([sum(r[k] for r in matches) for k in EXPERTS])
        shrunk = (sums + cfg["prior"] * avg) / (len(matches) + cfg["prior"])
        pooled, conditional = weights(avg), weights(shrunk)
    return (
        pooled,
        conditional,
        {
            "available": len(old),
            "matching": len(matches),
            "train_first": ends[0] if ends else "",
            "train_end": ends[-1] if ends else "",
            "active": enabled,
        },
    )


def _routes(rule, pooled, conditional):
    fixed = np.asarray(rule["points"], float) / 100
    weights = {
        **dict(zip(EXPERTS, np.eye(4), strict=True)),
        "equal": EQUAL,
        "flat": EQUAL,
        "mix": fixed,
        "scale": EQUAL,
        "route": fixed,
        "pool": pooled,
        "conditional": conditional,
        "smart": conditional,
    }
    cap = {k: 0.98 for k in ARMS}
    cap.update(
        {"flat": 0.80, **dict.fromkeys(("scale", "route", "smart"), rule["cap"])}
    )
    guard(
        list(weights) == list(ARMS)
        and all(0 < v <= 0.98 for v in cap.values())
        and all(np.min(v) >= 0 and abs(v.sum() - 1) < 1e-12 for v in weights.values()),
        "权重或股票仓位上限异常",
    )
    return weights, cap


def score(rows, labels):
    plan = read(PLAN)
    cfg = plan["learner"]
    data = rows.reset_index(drop=True)
    labels = labels.reset_index(drop=True)
    _validate(data, labels)
    source = data[list(EXPERTS)].to_numpy(float)
    arrays = {f: np.zeros(len(data)) for k in ARMS for f in [k, k + "_cap"]}
    common = ["state", *METRICS, "execute", "sample", "t"]
    weeks = data.groupby("signal", sort=True)
    guard((weeks[common].nunique(dropna=False) == 1).all().all(), "同周行情不唯一")
    decisions, events = [], []
    for day, ix in weeks.indices.items():
        row = data.iloc[ix[0]]
        state = regime(row.state, *row[METRICS])
        pooled, conditional, details = fit(events, day, state, cfg)
        weights, cap = _routes(plan["rules"][state], pooled, conditional)
        raw = source[ix]
        pct = rankdata(raw, axis=0) / len(ix)
        for k, w in weights.items():
            arrays[k][ix] = (
                raw[:, EXPERTS.index(k)] if k in EXPERTS else np.round(pct @ w, 12)
            )
            arrays[k + "_cap"][ix] = cap[k]
            decisions.append(
                {
                    "signal": day,
                    "execute": row.execute,
                    "sample": row["sample"],
                    "arm": k,
                    "original": row.state,
                    "state": state,
                    "cap": cap[k],
                    **row[METRICS].to_dict(),
                    **details,
                    **dict(zip(EXPERTS, w, strict=True)),
                }
            )
        # Only the verification table contains future observations. fit() releases
        # each event to the decision process strictly after its endpoint.
        if row["sample"] != "snapshot":
            event = outcome(labels, ix, raw, state, day, cfg)
            if event:
                events.append(event)
    return (
        pd.concat([data[META], pd.DataFrame(arrays)], axis=1),
        pd.DataFrame(decisions),
        pd.DataFrame(events),
    )


def baskets(watch):
    w = watch.reset_index(drop=True)
    guard(
        len(w) == w.code.nunique() == 300
        and w.signal.eq("2026-12-25").all()
        and w["sample"].eq("snapshot").all()
        and w.execute.eq("").all(),
        "盘前名单缺失或日期错误",
    )
    cfg = {
        "industry_limit": 4,
        "positions": 20,
        "keep_rank": 60,
        "max_names_per_industry": 4,
    }
    record = w.set_index("code").to_dict("index")
    detail = []
    for k in ARMS:
        chosen = choose(record, k, {}, cfg)
        check = select(w.rename(columns={k: "buffered"}), "buffered", {}, cfg)
        guard(chosen == check and len(set(chosen)) == 20, "静态名单或行业约束不同")
        piece = w[KEYS + ["industry"]].copy()
        piece["arm"] = k
        piece["member"] = piece.code.isin(chosen)
        piece["score"] = w[k]
        piece["rank"] = (
            piece.code.map({c: i + 1 for i, c in enumerate(chosen)})
            .fillna(0)
            .astype(int)
        )
        detail.append(piece)
    return pd.concat(detail, ignore_index=True)
