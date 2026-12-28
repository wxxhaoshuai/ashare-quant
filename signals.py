"""Weekly walk-forward scoring. Every model has a dated training manifest and no overlapping outcome."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import Market
from ingest import sha, write_json
from reconcile import checked


def setup_openmp():
    # On arm64 macOS, use the OpenMP runtime shipped in sklearn's wheel if Homebrew is absent.
    if sys.platform == "darwin" and "DYLD_LIBRARY_PATH" not in os.environ:
        import importlib.util

        spec = importlib.util.find_spec("sklearn")
        if spec and spec.origin:
            folder = Path(spec.origin).parent / ".dylibs"
            if (folder / "libomp.dylib").is_file():
                os.execve(
                    sys.executable,
                    [sys.executable, *sys.argv],
                    dict(os.environ, DYLD_LIBRARY_PATH=str(folder)),
                )


def training_indices(t, signals, ends, targets, weeks):
    known = (signals < t) & (ends <= t) & np.isfinite(targets)
    vintages = np.unique(signals[known])[-weeks:]
    if len(vintages) == 0:
        raise ValueError(f"no matured labels for {t}")
    return np.flatnonzero(known & (signals >= vintages[0]))


def fit_model(x, y, train, test, cfg):
    import lightgbm as lgb

    params = {k: v for k, v in cfg.items() if k not in ("train_weeks", "rounds")}
    params.update(
        objective="regression",
        verbosity=-1,
        num_threads=4,
        deterministic=True,
        force_col_wise=True,
        feature_pre_filter=False,
    )
    dataset = lgb.Dataset(x[train], label=y[train], free_raw_data=True)
    model = lgb.train(params, dataset, num_boost_round=cfg["rounds"])
    score = model.predict(x[test], num_threads=4)
    return score, model


def load_features(m):
    info = json.loads((m.path / "features.json").read_bytes())
    checked(
        m.key == info["key"]
        and sha(m.path / "features.parquet") == info["features"]
        and sha(m.path / "labels.parquet") == info["labels"],
        "inputs changed; regenerate features",
    )
    x, y = [pd.read_parquet(m.path / f"{file}.parquet") for file in ("features", "labels")]
    checked(x[["t", "j"]].equals(y[["t", "j"]]) and y.available.eq(y.t + 6).all(), "label alignment")
    checked(
        len(info["columns"]) == 158 and set(info["columns"]).isdisjoint(y.columns), "label in features"
    )
    return info, x, y


def score_frame(m, x, rows, values):
    z = x.iloc[rows][["t", "j", "momentum", "medium", "volatility"]].copy()
    p = m.panel
    t = int(z.t.iloc[0])
    signal, execute = m.days[t : t + 2]
    z["signal"] = signal
    z["execute"] = execute
    z["code"] = p.codes[z.j.to_numpy()]
    z["alpha"] = values
    z["defensive"] = 0.60 * z.volatility.rank(ascending=False, pct=True) + 0.40 * z.medium.rank(
        pct=True
    )
    z["buffered"] = values
    z["industry"] = z.code.map(m.industry(signal)).fillna("")
    checked(
        len(z.code.unique()) == len(z)
        and np.isfinite(z[["alpha", "momentum", "defensive"]]).all().all(),
        f"invalid scores {signal}",
    )
    return z


def run(m, holdout=False):
    import lightgbm as lgb

    start = time.monotonic()
    cfg = m.cfg
    info, x, labels = load_features(m)
    values = x[info["columns"]].to_numpy(dtype=np.float32, copy=True)
    y = labels.target.to_numpy()
    signal = x.t.to_numpy()
    ends = labels.available.to_numpy()
    times = np.unique(signal)
    start_dt = cfg["reserved" if holdout else "validation"][0]
    target = [int(t) for t in times if start_dt <= m.days[t + 1] <= m.last]
    # Keep data snapshots and code revisions separate, allowing interrupted runs to resume safely.
    import hashlib

    key = hashlib.sha256(
        (m.key + info["features"] + info["labels"] + sha(Path(__file__)) + lgb.__version__).encode()
    ).hexdigest()
    folder = m.path / "models" / key
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    fits = []
    for i, t in enumerate(target, 1):
        dt = m.days[t]
        path = folder / f"{dt}.parquet"
        log = folder / f"{dt}.json"
        model_file = folder / f"{dt}.txt"
        if log.is_file():
            fit = json.loads(log.read_bytes())
            checked(
                sha(path) == fit["score_sha256"] and sha(model_file) == fit["model_sha256"],
                "bad checkpoint",
            )
            z = pd.read_parquet(path)
        else:
            mask = training_indices(t, signal, ends, y, cfg["model"]["train_weeks"])
            rows = np.flatnonzero(signal == t)
            checked(
                len(mask) > 50000 and max(ends[mask]) <= t and t < min(ends[rows]),
                f"invalid train dates at {dt}",
            )
            val, model = fit_model(values, y, mask, rows, cfg["model"])
            z = score_frame(m, x, rows, val)
            model.save_model(str(model_file))
            z.to_parquet(path, index=False)
            fit = dict(
                signal=dt,
                cutoff=dt + "T" + cfg["cutoff"],
                execute=m.days[t + 1],
                train_rows=len(mask),
                first_train_signal=m.days[int(signal[mask[0]])],
                last_train_signal=m.days[int(signal[mask[-1]])],
                last_observed_outcome=m.days[int(ends[mask].max())],
                eligible=len(rows),
                unknown_industry=int((z.industry == "").sum()),
                score_sha256=sha(path),
                model_sha256=sha(model_file),
            )
            write_json(log, fit)
        frames.append(z)
        fits.append(fit)
        if i == 1 or i % 20 == 0 or i == len(target):
            print(
                f"{i}/{len(target)} scored {dt}, {len(z)} names, {time.monotonic() - start:.1f}s",
                flush=True,
            )
    z = pd.concat(frames, ignore_index=True)
    z.to_parquet(m.path / "scores.parquet", index=False)
    write_json(
        m.path / "scores.json",
        dict(
            key=m.key,
            version=key,
            sha256=sha(m.path / "scores.parquet"),
            code_hash=sha(Path(__file__)),
            lightgbm=lgb.__version__,
            fits=fits,
        ),
    )
    return z


if __name__ == "__main__":
    setup_openmp()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    if args.holdout:
        from evaluation import check_lock

        check_lock()
    run(Market("all" if args.holdout else "dev"), args.holdout)
