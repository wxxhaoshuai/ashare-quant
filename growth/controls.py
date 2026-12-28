"""Recompute both price rules from bars, without access to valuations, models or labels."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import check_lock
from growth import CACHE, OUT
from growth.audit import control_replay, validate_campaign
from growth.collect import checked_file
from growth.design import RECORD, design, load
from growth.inputs import (
    CORRECTIONS,
    add_distribution,
    bars,
    extensions,
    price_history,
    review_actions,
    source_paths,
)
from growth.model import score_times
from growth.trade import write_campaign
from ingest import sha
from paper import immutable
from reconcile import checked

RECEIPT = OUT / "price-controls.json"


def from_prices(m, plan):
    p = m.panel
    index = m.index["000300"]
    risk = plan["exposure"]
    strong = index >= index.rolling(risk["index_days"]).mean()
    vol = index.pct_change(fill_method=None).rolling(risk["vol_days"]).std() * np.sqrt(
        risk["annual_sessions"]
    )
    weekly = []
    for t in score_times(m):
        decision, day = m.days[t : t + 2]
        ids = p.eligible(t, m.universe.members(day, decision), m.cfg)
        c = p.c[t - 120 : t + 1].T[ids] * p.factor[t - 120 : t + 1].T[ids]
        normalized = c / 100
        daily = normalized[:, -60:] / normalized[:, -61:-1] - 1
        negative = np.minimum(0, c[:, -60:] / c[:, -61:-1] - 1)

        def rank(x, increasing=True):
            return pd.Series(x).rank(pct=True, ascending=increasing).to_numpy()

        low_vol = rank(daily.std(axis=1, ddof=1), False)
        middle = rank(normalized[:, -21] / normalized[:, 0] - 1)
        momentum = rank(normalized[:, -1] / normalized[:, -61] - 1)
        near = rank(c[:, -1] / c[:, -120:].max(axis=1))
        downside = rank(np.sqrt((negative**2).mean(axis=1)), False)
        sectors = m.industry(decision)
        weekly.append(
            pd.DataFrame(
                dict(
                    t=t,
                    j=ids,
                    signal=decision,
                    execute=day,
                    code=p.codes[ids],
                    industry=[sectors.get(name, "") for name in p.codes[ids]],
                    base=0.60 * low_vol + 0.40 * middle,
                    leader=0.35 * middle + 0.25 * momentum + 0.20 * near + 0.20 * downside,
                    strong=bool(strong[decision]),
                    index_vol=float(vol[decision]),
                    breadth=float(np.mean(c[:, -1] >= c[:, -60:].mean(axis=1))),
                )
            )
        )
    return pd.concat(weekly, ignore_index=True)


def check_scores(m, z, plan):
    other = from_prices(m, plan)
    for key in other.columns:
        checked(np.array_equal(other[key].to_numpy(), z[key].to_numpy()), f"dependent price rule {key}")
    return dict(rows=len(other), fields=other.columns.tolist())


def independently_run():
    check_lock()
    plan = design()
    m = price_history()
    sources, missing = source_paths("actions")
    checked(not missing, "cash and bonus records incomplete")
    sources += [
        checked_file(p)
        for p in (CACHE / "exits").glob("*_????.parquet")
        if p.stem not in {q.stem for q in sources}
    ]
    rules = load(CORRECTIONS)
    events, report = review_actions(bars(), extensions(), sources, rules, m.days)
    checked(
        not report["issues"] and report["corrections"] == len(rules) and not report["missing_files"],
        "unreviewed corporate actions",
    )
    for event in events.values():
        add_distribution(m, event)
    z = from_prices(m, plan)
    equivalence = control_replay(m, z, plan)
    outcomes = {}
    with tempfile.TemporaryDirectory(prefix="price-only-", dir=OUT) as tmp:
        for arm in plan["strategies"]:
            if arm["signal"] not in ("base", "leader"):
                continue
            folder = Path(tmp) / arm["id"]
            info = write_campaign(m, plan, z, arm, "standard", folder)
            validate_campaign(m, plan, arm, "standard", folder)
            outcomes[arm["id"]] = dict(
                audit=sha(folder / "audit.json"), result=sha(folder / "outcomes.json")
            )
            print(
                arm["id"],
                "reviewed",
                info["summary"],
                info["full"]["cagr"],
                info["full"]["drawdown"],
                flush=True,
            )
    immutable(
        RECEIPT,
        dict(
            plan=sha(RECORD),
            adjustments=sha(CORRECTIONS),
            source=sha(Path(__file__)),
            outcomes=outcomes,
            control=equivalence,
        ),
    )


def compare_independent(folder):
    info = load(RECEIPT)
    checked(
        info["plan"] == sha(RECORD)
        and info["adjustments"] == sha(CORRECTIONS)
        and info["source"] == sha(Path(__file__))
        and set(info["outcomes"]) == {"base", "leader", "guard"},
        "different controls",
    )
    for name, r in info["outcomes"].items():
        original = folder / "accounts" / name / "standard"
        checked(
            r["audit"] == sha(original / "audit.json")
            and r["result"] == sha(original / "outcomes.json"),
            f"non-price inputs leaked into {name}",
        )
    return len(info["outcomes"]) * 74


if __name__ == "__main__":
    independently_run()
