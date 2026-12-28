"""Cross-check frozen control, time cutoffs and all saved accounts against original unadjusted bars."""

from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from backtest import SCENARIOS, load_scores
from evaluation import latest
from features import Panel, blocks, causal_adjustments
from growth import CACHE
from growth.design import design, load
from growth.goals import Trial, calendar_trials, summary
from growth.model import (
    EXTRA_COLS,
    MODELS,
    build_labels,
    extras,
    score_times,
    value_panels,
)
from growth.trade import TABLES, exposure, measure, prepare, reconcile, simulate
from ingest import sha
from ledger import fen, price_limits
from reconcile import checked
from signals import fit_model, load_features, training_indices


def control_replay(m, z, plan):
    """2021+ recalculated with fresh cash to match v1, without accessing the prior holdout."""
    date, till = m.cfg["validation"][0], m.cfg["development_test"][-1]
    first = next(i for i, d in enumerate(m.days) if d >= date)
    trial = Trial("full", m.days[first - 1], m.days[first], till, False)
    ref = load_scores(m)
    data = z.loc[z.execute >= date]
    for k in ["signal", "execute", "code", "industry", "defensive"]:
        checked(
            np.array_equal(data["base" if k == "defensive" else k].values, ref[k].values),
            f"control score changed: {k}",
        )
    arm = plan["strategies"][0]
    prepared = prepare(m, z, arm)
    matched = []
    for scenario in SCENARIOS:
        b = simulate(m, prepared, plan, arm, scenario, trial)
        reconcile(m, b, scenario)
        for name in TABLES:
            target = latest().parent / "defensive" / scenario / f"{name}.parquet"
            expected = pd.read_parquet(target)
            actual = pd.DataFrame(b[name])
            if name == "schedule":
                actual["strategy"] = "defensive"
            pd.testing.assert_frame_equal(expected, actual[expected.columns], check_exact=True)
            matched.append(f"{scenario}/{name}")
    return dict(rows=len(ref), matched=matched)


def temporal_audit(m, z, folder):
    """Physically cut feature arrays and quotes at fitted dates. Retrain without the suffix."""
    plan = design()
    cfg = plan["fitting"]
    meta, x_all, _ = load_features(m)
    panel = m.panel
    full_labels = pd.read_parquet(folder / "training_outcomes.parquet")
    refits = score_times(m)[:: cfg["refit_weeks"]]
    verified = []
    raw = pd.read_parquet(CACHE / "values.parquet")
    for cut in [refits[0], refits[len(refits) // 2], refits[-1]]:
        d = m.days[cut]
        short = Panel.__new__(Panel)
        for field in ("days", "c", "prev", "o", "open_active", "h", "low", "volume", "amount"):
            setattr(short, field, getattr(panel, field)[: cut + 1])
        short.t = {day: i for i, day in enumerate(short.days)}
        short.j = panel.j
        short.factor = causal_adjustments(short.c, short.prev)
        short.adj_open = short.o * short.factor / 100
        x = x_all.loc[x_all.t <= cut].copy()
        test = np.flatnonzero(x.t.to_numpy() == cut)
        # Rebuild the signal-day Alpha158 values directly from the trailing windows.
        current = blocks(short, x.t.to_numpy()[test], x.j.to_numpy()[test])
        pd.testing.assert_frame_equal(current, x.iloc[test].reset_index(drop=True), check_exact=True)
        f = extras(short, x, value_panels(short, raw.loc[raw.date <= d]), cfg["valuation_lag_sessions"])
        labels = build_labels(short, x, cfg)
        pure = x[meta["columns"]].to_numpy(dtype=np.float32)
        extra = f.groupby("t", sort=False)[EXTRA_COLS].rank(pct=True).to_numpy(dtype=np.float32)
        compare = z.loc[z.t == cut]
        for name in ["base", "leader", "quality"]:
            checked(np.array_equal(f[name].to_numpy()[test], compare[name].to_numpy()), "future factor")
        for arm in MODELS:
            prefix = "tail" if arm == "tail" else "rank"
            y = labels[prefix + "_label"].to_numpy()
            ends = labels[prefix + "_end"].to_numpy()
            known = np.flatnonzero(ends <= cut)
            checked(
                np.isnan(y[ends > cut]).all()
                and np.array_equal(
                    y[known], full_labels[prefix + "_label"].to_numpy()[known], equal_nan=True
                ),
                "target did not mature at recorded date",
            )
            train = training_indices(cut, x.t.to_numpy(), ends, y, cfg["train_weeks"])
            feats = pure if arm == "price" else np.column_stack([pure, extra])
            score, _ = fit_model(
                feats, y, train, test, {**m.cfg["model"], "train_weeks": cfg["train_weeks"]}
            )
            diff = float(np.max(np.abs(score - compare[arm].to_numpy())))
            checked(diff <= 1e-12, f"future dependence at {d}/{arm}: {diff}")
            verified.append(
                dict(
                    through=d,
                    arm=arm,
                    train_rows=len(train),
                    last_label=m.days[int(ends[train].max())],
                    max_error=diff,
                )
            )
    return verified


def validate_book(m, plan, trial, arm, book, scenario, *, exit_on=None):
    """Recompute cash, holdings, settlements and charges from persisted transactions."""
    proof = reconcile(m, book, scenario)
    info = measure(m, book, plan, trial)
    for payment in book["distributions"]:
        if payment["kind"] != "distribution":
            continue
        d = payment["date"]
        (action,) = [a for a in m.actions[d] if a.code == payment["code"]]
        n = payment["shares"]
        amount = (action.cash * n * 100).to_integral_value(rounding=ROUND_HALF_UP)
        reserve = (
            (action.cash + action.gift) * n * Decimal(str(m.cfg["dividend_reserve"])) * 100
        ).to_integral_value(rounding=ROUND_HALF_UP)
        checked(
            (payment["gross"], payment["reserve"], payment["delta"], payment["listed"], payment["pay"])
            == (
                amount,
                reserve,
                int(n * (action.gift + action.split)),
                action.listed,
                action.pay if action.cash else d,
            ),
            "distribution amount or date mismatch",
        )
    prior = plan["capital_cny"] * 100
    cash = peak = prior
    pending = {}
    opening_assets = Counter()
    if arm["risk"] == "peaks":
        for h in book["holdings"]:
            t = m.panel.t[h["date"]]
            opening_assets[h["date"]] += h["shares"] * int(m.panel.o[t, m.panel.j[h["code"]]])
    for r in book["orders"]:
        c, n = r["code"], r["filled"]
        day = r["date"]
        t = m.panel.t[day]
        checked(m.days[t - 1] == r["signal"], "non-adjacent order date")
        j = m.panel.j[c]
        checked(
            fen(float(m.panel.adv[t - 1, j]) * m.cfg["max_order_adv"]) == r["capacity"],
            "future trading volume",
        )
        if n:
            px = r["price"]
            lo, hi = price_limits(c, day, int(m.panel.prev[t, j]), bool(m.panel.st[t, j]))
            checked(
                lo <= px <= hi and (px < hi if n > 0 else px > lo), "fill outside allowed price range"
            )
            if n > 0 and SCENARIOS[scenario][1]:
                ceiling = price_limits(c, day, int(m.panel.c[t - 1, j]), False)[1]
                checked(r["ceiling"] == ceiling and px <= ceiling, "unfunded opening price")
            if arm["risk"] == "peaks":
                opening_assets[day] += sum(r[k] for k in ("commission", "stamp", "transfer", "impact"))
            checked(
                m.panel.open_active[t, m.panel.j[c]] and abs(n) * px <= r["capacity"], "invalid fill"
            )
            if n > 0:
                checked(not m.panel.st[t, m.panel.j[c]], "risk-warning purchase")
                pending[day] = (
                    pending.get(day, 0)
                    + n * px
                    + sum(r[k] for k in ("commission", "stamp", "transfer", "impact"))
                )
    schedule = {r["date"]: r for r in book["schedule"]}
    checked(len(schedule) == len(book["schedule"]) and len(schedule) > 0, "duplicate schedule")
    requests = Counter(o["date"] for o in book["orders"])
    checked(
        len(requests) <= len(schedule)
        and set(requests) <= set(schedule)
        and all(w["planned_orders"] == requests[d] for d, w in schedule.items()),
        "unscheduled orders",
    )
    counts = Counter(r["date"] for r in book["targets"])
    for r in book["nav"]:
        d = r["date"]
        if SCENARIOS[scenario][1]:
            checked(pending.get(d, 0) <= cash, "prefunded purchase used sale proceeds")
        if d in schedule:
            w = schedule[d]
            checked(w["signal"] == m.days[m.panel.t[d] - 1], "invalid decision date")
            planned = exposure(
                arm["risk"],
                w["strong"],
                w["breadth"],
                w["index_vol"],
                prior,
                peak,
                plan["exposure"],
                goal=plan["goal"],
            )
            if arm["risk"] in ("cushion", "peaks"):
                # An independent computation from last close and prior ledgers for d = 25%.
                reference = max(0.0, min(0.98, 4 - 3 * peak / prior))
                checked(abs(planned - reference) < 1e-12, "drawdown budget mismatch")
            if exit_on and d >= exit_on:
                planned = 0.0
            checked(
                (w["prior_equity"], w["prior_peak"]) == (prior, peak)
                and w["strategy"] == arm["id"]
                and w["exposure"] == planned
                and counts[d] == w["target_count"] == arm["n"],
                "target count, equity or risk budget mismatch",
            )
        cash = r["cash"]
        prior = r["equity"]
        if arm["risk"] == "peaks":
            # Independent reconstruction using positions after execution, not pre-trade holdings.
            peak = max(peak, cash + r["receivable"] + opening_assets[d])
        peak = max(prior, peak)
    return proof, info


def verify_files(folder):
    audit = load(folder / "audit.json")
    for name, digest in audit["files"].items():
        checked(sha(folder / f"{name}.parquet") == digest, f"changed ledger: {folder.name}/{name}")
    return audit


def validate_campaign(m, plan, arm, scenario, folder):
    audit = verify_files(folder)
    expected = load(folder / "outcomes.json")
    full, trials = calendar_trials(m.days, plan)
    rows = []
    tables = {k: pq.ParquetFile(folder / f"{k}.parquet") for k in audit["files"]}
    used = {k: set() for k in tables}
    try:
        for trial in [full, *trials]:
            account = audit["accounts"][trial.key]
            book = {name: [] for name in TABLES}
            for name, i in account["groups"].items():
                table = tables[name].read_row_group(i)
                checked(
                    i not in used[name]
                    and table.column("trial").to_pylist() == [trial.key] * len(table),
                    "invalid ledger index",
                )
                used[name].add(i)
                book[name] = table.drop(["trial"]).to_pylist()
            proof, info = validate_book(m, plan, trial, arm, book, scenario)
            checked({**proof, "groups": account["groups"]} == account, "reconciliation drift")
            rows.append(info)
        checked(
            all(len(used[name]) == t.num_row_groups for name, t in tables.items()), "unclaimed tables"
        )
    finally:
        for t in tables.values():
            t.close()
    primary = rows.pop(0)
    checked(
        expected
        == dict(
            strategy=arm["id"],
            scenario=scenario,
            full=primary,
            trials=rows,
            summary=summary(rows, primary),
        ),
        "results disagree with independently read books",
    )
    return {
        k: sum(a[k] for a in audit["accounts"].values())
        for k in ["days", "orders", "payments", "marks", "max_difference_fen"]
    }
