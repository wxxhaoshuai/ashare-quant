"""Independently rebuild dated feature rows and reproduce one historical fit with the future removed."""

import argparse

import numpy as np
import pandas as pd

from backtest import load_scores
from features import Market, Panel, blocks, forward_label, weekly_indices
from ingest import ROOT, write_json
from reconcile import checked
from signals import fit_model, load_features, setup_openmp, training_indices
from universe import blocked


def validate(m, replay=True):
    info, x, y = load_features(m)
    p = m.panel
    frame = pd.read_parquet(m.path / "bars.parquet")
    terms = []
    for day in ["2017-07-14", "2019-04-26", "2021-06-11", "2022-10-28", "2023-12-29", "2024-06-07"]:
        t = p.t[day]
        loc = x.index[x.t == t].to_numpy()
        checked(len(loc) > 10, "missing reference week")
        ids = x.j.to_numpy()[loc]
        # Only as-of rows and names. No prices or identifiers beyond this signal.
        cut = frame[frame.date.le(day) & frame.code.isin(p.codes[ids])]
        subset = Panel(cut, m.days[: t + 1])
        rows = np.array([subset.j[c] for c in p.codes[ids]])
        manual = blocks(subset, np.full(len(ids), t), rows)
        observed = x.iloc[loc]
        features = info["columns"] + ["volatility", "medium", "momentum"]
        np.testing.assert_allclose(
            manual[features].to_numpy(),
            observed[features].to_numpy(),
            rtol=1e-7,
            atol=1e-8,
            equal_nan=True,
        )
        checked(
            set(observed.j.map(lambda j: p.codes[j])) <= set(m.universe.members(m.days[t + 1], day)),
            "future member",
        )
        chosen = loc[np.isfinite(y.label.to_numpy()[loc])]
        tests = chosen[np.linspace(0, len(chosen) - 1, 10, dtype=int)]
        for idx in tests:
            j = int(x.at[idx, "j"])
            close = p.c[t - 60 : t + 1, j].astype("float64")
            base = p.prev[t - 60 : t + 1, j]
            # Independent, local-origin adjusted series from the raw reference return chain.
            px = np.r_[1.0, (close[1:] / base[1:]).cumprod()]
            expected_target = (float(p.o[t + 6, j]) / p.o[t + 1, j]) * np.prod(
                p.c[t + 1 : t + 6, j].astype(float) / p.prev[t + 2 : t + 7, j]
            ) - 1
            ref = {
                "KMID": p.c[t, j] / p.o[t, j] - 1,
                "MA20": px[-20:].mean() / px[-1],
                "STD20": px[-20:].std(ddof=1) / px[-1],
                "ROC60": 1 / px[-1],
                "momentum": px[-1] - 1,
                "RSV20": None,
                "BETA30": np.polyfit(np.arange(30), px[-30:], 1)[0] / px[-1],
                "QTLU10": np.quantile(px[-10:], 0.8) / px[-1],
                "OPEN0": p.o[t, j] / p.c[t, j],
                "LOW0": p.low[t, j] / p.c[t, j],
                "VWAP0": p.amount[t, j] * 100 / (p.volume[t, j] * p.c[t, j]),
            }
            mult = px[-20:] / close[-20:]
            lo = (p.low[t - 19 : t + 1, j] * mult).min()
            hi = (p.h[t - 19 : t + 1, j] * mult).max()
            ref["RSV20"] = (px[-1] - lo) / (hi - lo + 1e-12)
            for k, v in ref.items():
                checked(
                    np.isclose(float(x.at[idx, k]), v, rtol=2.0e-6, atol=1.0e-7),
                    f"feature {k} {day} {p.codes[j]}",
                )
            checked(abs(float(y.at[idx, "label"]) - expected_target) < 1.0e-9, "wrong opening label")
        terms.append(
            dict(
                signal=day,
                rows=len(ids),
                features=len(features),
                cases=len(tests),
                individual_formula_checks=len(tests) * len(ref),
                future_removed=True,
            )
        )
    result = dict(tests=terms, snapshot=m.manifest["snapshot"], status="pass")
    if replay:
        z = load_scores(m)
        t = p.t["2021-06-11"]
        targets = y.target.to_numpy()
        times = x.t.to_numpy()
        endpoints = y.available.to_numpy()
        mask = training_indices(t, times, endpoints, targets, m.cfg["model"]["train_weeks"])
        ii = np.where(times == t)[0]
        # Recompute eligibility, features and training labels with the post-cutoff
        # raw bars physically omitted. Only the calendar includes the next session.
        past = Panel(frame[frame.date.le(m.days[t])], m.days[: t + 1])
        tt, jj = [], []
        for i in weekly_indices(m.days[: t + 2]):
            day, next_day = m.days[i : i + 2]
            if day < m.cfg["train_start"] or blocked(day) or blocked(next_day):
                continue
            universe = m.universe.members(next_day, day)
            available = [c for c in universe if c in past.j]
            eligible = past.eligible(i, available, m.cfg)
            tt.extend([i] * len(eligible))
            jj.extend(eligible)
        tt = np.asarray(tt, dtype=np.int32)
        jj = np.asarray(jj, dtype=np.int32)
        maturity = tt + 6
        visible = maturity <= t
        raw = np.full(len(tt), np.nan)
        raw[visible] = forward_label(past.adj_open, past.open_active, tt[visible], jj[visible])
        ranks = pd.Series(raw).groupby(tt).rank(pct=True).to_numpy() - 0.5
        tm = training_indices(t, tt, maturity, ranks, m.cfg["model"]["train_weeks"])
        np.testing.assert_allclose(ranks[tm], targets[mask], rtol=0, atol=1.0e-12)
        cases = np.r_[tm, np.flatnonzero(tt == t)]
        checked(
            np.array_equal(past.codes[jj[cases]], p.codes[x.j.to_numpy()[np.r_[mask, ii]]]),
            "membership changed under truncation",
        )
        xx = np.concatenate(
            [
                blocks(past, tt[part], jj[part])[info["columns"]].to_numpy(dtype=np.float32)
                for part in np.array_split(cases, 24)
            ]
        )
        train = np.arange(len(tm))
        test = np.arange(len(tm), len(xx))
        pred, _ = fit_model(xx, ranks[tm], train, test, m.cfg["model"])
        actual = z[z.t == t]
        checked(np.array_equal(actual.j.to_numpy(), x.j.to_numpy()[ii]), "inconsistent row order")
        max_gap = float(np.max(np.abs(pred - actual.alpha.to_numpy())))
        checked(max_gap < 1.0e-9, "future-free prediction mismatch")
        result["fit"] = dict(
            signal=m.days[t],
            last_label=m.days[int(endpoints[mask].max())],
            training=len(mask),
            predictions=len(ii),
            max_gap=max_gap,
        )
    write_json(ROOT / "reports" / "temporal-audit.json", result)
    print(
        "Validated",
        sum(k["rows"] for k in terms),
        "rows and",
        sum(k["cases"] for k in terms),
        "raw labels",
        result.get("fit", ""),
    )
    return result


if __name__ == "__main__":
    setup_openmp()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features-only", action="store_true")
    opts = ap.parse_args()
    validate(Market(), not opts.features_only)
