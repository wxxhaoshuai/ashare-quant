"""Walk-forward LightGBM, grouped TreeSHAP and explicit feature ablations."""

import hashlib
import itertools
import json

import numpy as np
import pandas as pd

from flow import PLAN
from flow.features import IDS, KINDS
from growth.design import design, load
from growth.model import fit_schedule
from reconcile import checked
from signals import fit_model

KEYS = ["technical", "pressure", "value", "sector", "market"]
CREDIT = ["part_" + k for k in KEYS]


def combine(dev, late):
    z1, x1, y1 = dev
    z2, x2, y2 = late
    checked(
        z1.t.max() < z2.t.min() and z1.signal.max() < z2.signal.min(), "跨期信号冲突"
    )
    checked(
        list(x1) == list(x2) == KEYS
        and all(x1[k].columns.equals(x2[k].columns) for k in KEYS),
        "分组特征变化",
    )
    z = pd.concat([z1, z2], ignore_index=True)
    y = pd.concat([y1, y2], ignore_index=True)
    x = {k: pd.concat([x1[k], x2[k]], ignore_index=True) for k in KEYS}
    checked(
        len(z) == len(y)
        and z[["t", "j"]].equals(y[["t", "j"]])
        and z.t.is_monotonic_increasing
        and not z.duplicated(["code", "signal"]).any()
        and not y.loc[z["sample"] == "snapshot", "gain"].notna().any(),
        "输入越界",
    )
    return z, x, y


def matrix(features, keys):
    columns = [c for k in keys for c in features[k]]
    checked(
        len(columns) == len(set(columns))
        and keys[0] == "technical"
        and len(features["technical"].columns) == 158
        and all(features[k].columns.tolist() == KINDS[k] for k in keys[1:])
        and not set(columns)
        & {"rank_label", "gain", "rank_end", "execute", "t", "code", "j", "outcome"},
        "输入含目标值或重复列",
    )
    return np.column_stack(
        [features[k].to_numpy(dtype=np.float32, copy=False) for k in keys]
    ), columns


def explain(model, values, features, scores):
    parts = model.predict(values, num_threads=4, pred_contrib=True)
    boundaries = np.cumsum([0] + [features[k].shape[1] for k in KEYS])
    grouped = np.column_stack(
        [parts[:, lo:hi].sum(axis=1) for lo, hi in itertools.pairwise(boundaries)]
        + [parts[:, -1]]
    )
    np.testing.assert_allclose(grouped.sum(axis=1), scores, atol=1e-10, rtol=0)
    # Report deviations from the weekly peer mean, including the sum check.
    return grouped


def fit_fold(a, y, obs, cut, train, test, params, dim):
    checked(
        train.size > 10000
        and obs[train].max() <= cut
        and np.isfinite(y[train]).all()
        and not np.intersect1d(train, test).size
        and dim == a.shape[1],
        "训练集越过信号或列错位",
    )
    score, model = fit_model(a, y, train, test, params)
    checked(np.isfinite(score).all() and len(score) == len(test), "得分不全")
    return score, model


def schedule(z, y, params):
    t = z.t.to_numpy()
    dates = z.loc[z["sample"] != "train", "t"].unique().tolist()
    outcomes = y.rank_label.to_numpy()
    ends = y.rank_end.to_numpy()
    checked(
        np.array_equal(ends, t + 21) and z.signal.is_monotonic_increasing,
        "预测期限变化",
    )
    return list(
        fit_schedule(
            t, ends, outcomes, dates, params["refit_weeks"], params["train_weeks"]
        )
    )


def train(z, x, y, days, settings, reference, *, output=None):
    plan = load(PLAN)
    cfg = plan["learner"]
    old = design()["fitting"]
    checked(
        cfg["refit_weeks"] == old["refit_weeks"]
        and cfg["train_weeks"] == old["train_weeks"]
        and cfg["horizon"] == old["ranking_horizon"]
        and cfg["valuation_lag"] == old["valuation_lag_sessions"],
        "研究时钟变化",
    )
    params = {**settings, "train_weeks": cfg["train_weeks"]}
    target = y.rank_label.to_numpy()
    ends = y.rank_end.to_numpy()
    folds = schedule(z, y, cfg)
    scored = z["sample"].ne("train")
    out = z.loc[scored].copy()
    order = z.loc[z["sample"].eq("dev"), IDS].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        order, reference[IDS], check_dtype=False, check_exact=True
    )
    records = []
    if output:
        output.mkdir(exist_ok=True, parents=True)
    for name, keys in plan["blocks"].items():
        a, cols = matrix(x, keys)
        inputs_sha = hashlib.sha256(json.dumps(cols).encode()).hexdigest()
        result = np.full(len(z), np.nan)
        attribution = (
            np.full((len(z), len(KEYS) + 1), np.nan) if name == "combined" else None
        )
        for i, (cut, ids, rows) in enumerate(folds):
            values, model = fit_fold(a, target, ends, cut, ids, rows, params, len(cols))
            checked(np.isnan(result[rows]).all(), "重复打分")
            result[rows] = values
            if attribution is not None:
                attribution[rows] = explain(model, a[rows], x, values)
            d = days[cut]
            serial = model.model_to_string().encode()
            digest = hashlib.sha256(serial).hexdigest()
            model_name = f"{name}-{d}.txt"
            if output:
                path = output / model_name
                if path.exists():
                    checked(
                        hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                        "存档模型不一致",
                    )
                else:
                    path.write_bytes(serial)
            records.append(
                {
                    "arm": name,
                    "from": d,
                    "to": z.signal.iloc[rows[-1]],
                    "last_label": days[int(ends[ids].max())],
                    "n": len(ids),
                    "predictions": len(rows),
                    "width": len(cols),
                    "columns_sha256": inputs_sha,
                    "model": model_name,
                    "sha256": digest,
                }
            )
            if (i + 1) % 32 == 0 or i + 1 == len(folds):
                print(name, i + 1, "/", len(folds), d, flush=True)
        checked(
            np.array_equal(np.isfinite(result), scored.to_numpy()), "预测区间与登记不同"
        )
        out[name] = result[scored]
        if name == "price":
            np.testing.assert_allclose(
                out.loc[out["sample"] == "dev", "price"],
                reference.price,
                rtol=0,
                atol=1e-12,
            )
        if attribution is not None:
            out[CREDIT + ["bias"]] = attribution[scored]
    out["fit"] = out.t.map(
        {int(t): days[c] for c, _, rows in folds for t in z.t.iloc[rows].unique()}
    )
    checked(
        out.fit.le(out.signal).all()
        and np.isfinite(out[CREDIT + ["bias"]]).all().all(),
        "评分解释或日期错误",
    )
    out["score"] = (
        (out.groupby("t").combined.rank() - 1)
        / (out.groupby("t").combined.transform("size") - 1)
        * 100
    )
    # Append outcomes only after all predictions and explanations have been sealed in memory.
    out["gain"] = y.loc[scored, "gain"]
    return out.reset_index(drop=True), records
