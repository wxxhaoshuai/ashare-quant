"""Exploratory correction of previously observed, walk-forward prediction errors."""

import numpy as np
import pandas as pd

from features import Market
from flow import HERE, OUT
from flow.accounts import campaign
from flow.archive import SAMPLES, SCENARIOS, book_inputs, check_scores, rules
from flow.features import IDS, SECTOR, VALUE
from flow.pressure import PRESSURE
from growth.design import load
from growth.inputs import market
from ingest import sha, write_json
from reconcile import checked

PLAN = HERE / "residual_plan.json"
NOTE = OUT / "residual_plan.json"
MORE = ["residual", "conditioned"]
FIELDS = [*PRESSURE, *VALUE, *SECTOR]
DIMS = len(FIELDS)
DELTAS = ["change_flow", "change_value", "change_sector", "change_market"]


def extended():
    reg = load(NOTE)
    checked(
        reg["plan"] == load(PLAN)
        and reg["initial_results"] == sha(OUT / "completed.json"),
        "追加实验必须绑定首版结果",
    )
    plan = rules()
    plan["groups"].update(reg["plan"]["arms"])
    plan["blocks"]["residual"] = ["technical", "pressure", "value", "sector"]
    plan["blocks"]["conditioned"] = [
        "technical",
        "pressure",
        "value",
        "sector",
        "market",
    ]
    return plan


def build_basis(z):
    g = z.groupby("t", sort=False)[FIELDS]
    known = g.transform("count")
    centered = (g.rank() - (known + 1) / 2) / known.replace(0, np.nan)
    x = centered.fillna(0.0).to_numpy()
    checked(z.breadth.between(0, 1).all() and np.abs(x).max() <= 0.5, "异常截面或广度")
    scaled = x * (2 * z.breadth.to_numpy()[:, None] - 1)
    return np.column_stack([x, scaled])


def correct(z):
    checked(
        z.index.equals(pd.RangeIndex(len(z)))
        and z.t.is_monotonic_increasing
        and not z.duplicated(["code", "signal"]).any(),
        "重叠二阶输入",
    )
    design = build_basis(z)
    targets = (z.groupby("t").gain.rank(pct=True) - 0.5 - z.price).to_numpy()
    t = z.t.to_numpy()
    dates = np.unique(t)
    first = {
        int(r.t): r.signal for r in z[["t", "signal"]].drop_duplicates().itertuples()
    }
    g = z.groupby("t", sort=True).indices
    # Compute sufficient statistics per signal and read only matured blocks at a refit.
    obs = {}
    for k, ids in g.items():
        usable = ids[np.isfinite(targets[ids])]
        if len(usable):
            a = design[usable]
            obs[k] = (a.T @ a / len(a), a.T @ targets[usable] / len(a))
    log = []
    result = z[["t", "j", "code", "signal", "price"]].copy()
    result[MORE + DELTAS] = np.nan
    penalty = 1 / 12
    for i in range(0, len(dates), 4):
        cut = dates[i]
        batches = dates[i : i + 4]
        rows = np.concatenate([g[d] for d in batches])
        known = [k for k in obs if k + 21 <= cut][-208:]
        active = len(known) >= 52
        if active:
            gram = np.mean([obs[k][0] for k in known], axis=0)
            rhs = np.mean([obs[k][1] for k in known], axis=0)
        for name, n in zip(MORE, [DIMS, 2 * DIMS], strict=True):
            w = (
                np.linalg.solve(gram[:n, :n] + penalty * np.eye(n), rhs[:n])
                if active
                else np.zeros(n)
            )
            d = design[rows, :n] * w
            result.loc[rows, name] = result.price.iloc[rows].to_numpy() + np.sum(
                d, axis=1
            )
            if name == "conditioned":
                for field, part in zip(
                    DELTAS, [d[:, :9], d[:, 9:15], d[:, 15:17], d[:, 17:]], strict=True
                ):
                    result.loc[rows, field] = part.sum(axis=1)
            log.append(
                {
                    "arm": name,
                    "cut": int(cut),
                    "day": first[cut],
                    "last": first[batches[-1]],
                    "active": active,
                    "training_weeks": len(known),
                    "target_end": int(known[-1] + 21) if known else None,
                    "coefficients": w.tolist(),
                }
            )
    checked(
        np.isfinite(result[MORE + DELTAS].values).all()
        and all(r["target_end"] is None or r["target_end"] <= r["cut"] for r in log),
        "追加预测未完成或越界",
    )
    np.testing.assert_allclose(
        result.conditioned,
        result.price + result[DELTAS].sum(axis=1),
        atol=1e-12,
        rtol=0,
    )
    return result, log


def base(root, key):
    return root / "residual" if key in MORE else root


def run(z=None, root=OUT):
    extended()
    dest = root / "residual"
    if (dest / "complete.json").is_file():
        return read(root)
    dest.mkdir(parents=True, exist_ok=True)
    if z is None:
        z = check_scores(root)
    scores, logs = correct(z)
    scores.to_parquet(dest / "predictions.parquet", index=False, compression="zstd")
    write_json(dest / "coefficients.json", {"basis": FIELDS, "fits": logs})
    studies = {}
    for sample, m in zip(SAMPLES, [market(), Market("all")], strict=True):
        data = z.loc[z["sample"] == sample, IDS].copy()
        data[MORE] = scores.loc[data.index, MORE]
        data = data.reset_index(drop=True)
        studies[sample] = {}
        for key in MORE:
            studies[sample][key] = {}
            for mode in SCENARIOS:
                result, book = campaign(
                    m, data[IDS + [key]], key, mode, recent=sample == "recent"
                )
                studies[sample][key][mode] = result
                loc = dest / "ledgers" / sample / key / mode
                loc.mkdir(parents=True, exist_ok=True)
                for table, seq in book.items():
                    pd.DataFrame(seq).to_parquet(
                        loc / f"{table}.parquet", index=False, compression="zstd"
                    )
                r = result["full"]
                print(
                    sample,
                    key,
                    mode,
                    r["total"],
                    r["risk"]["drawdown"],
                    sum(w["qualified"] for w in result["trials"]),
                    flush=True,
                )
    write_json(dest / "books.json", studies)
    write_json(
        dest / "complete.json",
        {
            "registration": sha(NOTE),
            "implementation": sha(HERE / "residual.py"),
            "source": book_inputs(root),
            "files": {
                str(p.relative_to(dest)): sha(p)
                for p in sorted(dest.rglob("*"))
                if p.is_file() and p.name != "complete.json"
            },
        },
    )
    return read(root)


def read(root=OUT):
    extended()
    dest = root / "residual"
    info = load(dest / "complete.json")
    checked(
        info["registration"] == sha(NOTE)
        and info["implementation"] == sha(HERE / "residual.py")
        and info["source"] == book_inputs(root)
        and all(sha(dest / k) == v for k, v in info["files"].items()),
        "追加试验指纹变化",
    )
    predictions = pd.read_parquet(dest / "predictions.parquet")
    books = load(dest / "books.json")
    audit = [v["audit"] for s in books.values() for g in s.values() for v in g.values()]
    checked(
        sum(w["accounts"] for w in audit) == 450
        and max(w["max_difference_fen"] for w in audit) == 0,
        "追加账本复核不符",
    )
    return predictions, books


def merged(z, books, root=OUT):
    predictions, extra = read(root)
    cols = ["t", "j", "code", "signal", "price"]
    pd.testing.assert_frame_equal(predictions[cols], z[cols], check_exact=True)
    out = pd.concat([z, predictions[MORE + DELTAS]], axis=1)
    results = {sample: {**books[sample], **extra[sample]} for sample in SAMPLES}
    return out, results
