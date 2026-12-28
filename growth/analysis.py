"""Diagnostics fixed across all nine arms. These summaries never influence the model or orders."""

from collections import Counter
from dataclasses import asdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from growth import HERE, cashout, cushion, peaks, risk
from growth.design import load
from growth.goals import benchmark_row, calendar_trials, summary
from growth.model import SCORE_NAMES
from growth.sizing import alternative
from growth.trade import read_account
from metrics import block_interval, ratio
from reconcile import checked


def rank_diagnostics(z, labels):
    """Spearman IC by signal week. Unmatured labels are absent, including recent dates."""
    matrix = z.merge(labels, on=["t", "j"], how="left", validate="one_to_one")
    results = {}
    for name in ["gain", "gain_long", "tail_label"]:
        f = matrix.loc[matrix[name].notna(), ["t", name, *SCORE_NAMES]]
        ranked = f.groupby("t", sort=False)[[name, *SCORE_NAMES]].rank(pct=True)
        centered = ranked - ranked.groupby(f.t).transform("mean")
        var = centered.pow(2).groupby(f.t).sum()
        cov = centered.mul(centered[name], axis=0).groupby(f.t).sum()
        ic = cov / np.sqrt(var.mul(var[name], axis=0))
        results[name] = {}
        for code in SCORE_NAMES:
            series = ic[code].dropna()
            results[name][code] = dict(
                weeks=len(series),
                mean=float(series.mean()),
                icir=ratio(series.mean(), series.std()),
                positive=float(series.gt(0).mean()),
            )
    return results


def economic_pnl(book, plan):
    """Aggregate ledger entries by original security lineage, including ending market value."""
    mergers = {s["old"]: s["new"] for s in load(HERE / "merger.json")}
    pnl, fees = Counter(), Counter()
    for r in book["orders"]:
        if not r["filled"]:
            continue
        code = mergers.get(r["code"], r["code"])
        paid = sum(r[k] for k in ("impact", "commission", "stamp", "transfer"))
        pnl[code] -= r["filled"] * r["price"] + paid
        fees[code] += paid
    for r in book["distributions"]:
        pnl[mergers.get(r["code"], r["code"])] += r["gross"] - r["reserve"]
    last = book["nav"][-1]
    for r in book["holdings"]:
        if r["date"] == last["date"]:
            pnl[mergers.get(r["code"], r["code"])] += r["value"]
    checked(sum(pnl.values()) == last["equity"] - plan["capital_cny"] * 100, "stock P&L drift")
    positive = sum(v for v in pnl.values() if v > 0)
    return dict(
        profit_fen=sum(pnl.values()),
        paid_fen=sum(fees.values()),
        names=len(pnl),
        contributors=sum(v > 0 for v in pnl.values()),
        top5_share=sum(max(0, v) for _, v in pnl.most_common(5)) / positive if positive else None,
        best5_fen=sum(v for _, v in pnl.most_common(5)),
        reasons=dict(Counter(r["reason"] for r in book["orders"])),
        lines=[dict(code=c, pnl_fen=v, fees_fen=fees[c]) for c, v in pnl.most_common()],
    )


def comparison(m, plan, q, folder):
    b = read_account(folder, names=["nav", "holdings", "orders", "distributions"])
    original = plan["capital_cny"] * 100
    daily = pd.DataFrame(b["nav"]).set_index("date")
    ret = daily.equity / daily.equity.shift(fill_value=original) - 1
    base = m.index.H00300.pct_change(fill_method=None).loc[daily.index]
    same_weight = base * daily.market.div(daily.equity).shift(fill_value=0)
    contribution = economic_pnl(b, plan)
    checked(contribution["paid_fen"] == q["full"]["cost_fen"], "inconsistent charges")
    proxy = float((1 + same_weight).prod() - 1)
    yearly = {}
    for year, sub in ret.groupby(ret.index.str[:4]):
        yearly[year] = dict(
            total=float((1 + sub).prod() - 1), benchmark=float((1 + base.loc[sub.index]).prod() - 1)
        )
    monthly = (1 + ret).groupby(ret.index.str[:7]).prod() - 1
    return dict(
        **contribution,
        matched_index=proxy,
        vs_matched=q["full"]["total"] - proxy,
        excess_interval=block_interval(ret, base, ret.index.tolist()),
        yearly=yearly,
        worst_month=monthly.idxmin(),
        worst_month_return=float(monthly.min()),
        positive_months=int(monthly.gt(0).sum()),
    )


def matched_changes(left, right):
    """One paired comparison for a single factor set or an exposure rule at a time."""
    a, b = left["trials"], right["trials"]
    checked([r["key"] for r in a] == [r["key"] for r in b], "unmatched restarts")
    ret = np.array([y["total"] - x["total"] for x, y in zip(a, b, strict=True)])
    dd = np.array([y["drawdown"] - x["drawdown"] for x, y in zip(a, b, strict=True)])
    return dict(
        left=left["strategy"],
        right=right["strategy"],
        n=len(a),
        higher_return=int((ret > 0).sum()),
        lower_risk=int((dd < 0).sum()),
        both=int(((ret > 0) & (dd < 0)).sum()),
        median_delta=float(np.median(ret)),
        median_risk_delta=float(np.median(dd)),
        change_in_hits=right["summary"]["hits"] - left["summary"]["hits"],
        full_cagr_delta=right["full"]["cagr"] - left["full"]["cagr"],
        full_drawdown_delta=right["full"]["drawdown"] - left["full"]["drawdown"],
    )


def overlap_checks(books):
    """Intersect actual start months, never a sum of hits in different scenarios."""
    names = ("standard", "double", "prefunded")
    checked(set(names) == set(books), "missing funding stress")
    starts = [r["key"] for r in books["standard"]["trials"]]
    checked(
        len(set(starts)) == len(starts)
        and all([r["key"] for r in q["trials"]] == starts for q in books.values()),
        "different trial dates",
    )
    common, fixed = [], []
    for trials in zip(*(books[s]["trials"] for s in names), strict=True):
        checked(len({r["fixed"] for r in trials}) == 1, "different fixed dates")
        if all(r["hit"] for r in trials):
            common.append(trials[0]["key"])
            if trials[0]["fixed"]:
                fixed.append(trials[0]["key"])
    full = all(q["full"]["within"] for q in books.values())
    return dict(
        common=common,
        distinct=cashout.disjoint_starts(common),
        fixed=fixed,
        full_within=full,
        full_max_dd=max(q["full"]["drawdown"] for q in books.values()),
    )


def budget_checks(plan, folder, references):
    """Post-hoc comparison. Each exposure rule starts with its own cash, holdings and high."""
    trials, pairs = {}, {}
    for spec in [*cushion.arms(plan), *peaks.arms(plan)]:
        key = spec["id"]
        bucket, ref = key.split("_", 1)
        trials[key] = {}
        pairs[key] = {}
        for mode in plan["scenarios"]:
            loc = folder / bucket / key / mode
            q = load(loc / "outcomes.json")
            checked(q["strategy"] == key and q["scenario"] == mode, "wrong budget study")
            schedule = read_account(loc, names=["schedule"])["schedule"]
            zero = [w["date"] for w in schedule if not w["exposure"]]
            q["no_risk_weeks"] = len(zero)
            q["first_zero"] = zero[0] if zero else None
            trials[key][mode] = q
            pairs[key][mode] = matched_changes(references[ref][mode], q)
    return dict(results=trials, pairs=pairs, overlap={k: overlap_checks(v) for k, v in trials.items()})


def evaluate(m, z, plan, folder):
    full, trials = calendar_trials(m.days, plan)
    bench = benchmark_row(m, full, plan)
    bench["cagr"] = (1 + bench["total"]) ** (
        365.2425 / (pd.Timestamp(full.last) - pd.Timestamp(full.anchor)).days
    ) - 1
    for col in ("hit", "touch", "doubled"):
        del bench[col]
    baseline = [benchmark_row(m, t, plan) for t in trials]
    benchmark = dict(full=bench, trials=baseline, summary=summary(baseline, bench))
    ic = rank_diagnostics(z, pd.read_parquet(folder / "training_outcomes.parquet"))
    rows = {}
    for spec in plan["strategies"]:
        key = spec["id"]
        rows[key] = {}
        for scenario in plan["scenarios"]:
            location = folder / "accounts" / key / scenario
            info = load(location / "outcomes.json")
            checked(info["strategy"] == key and info["scenario"] == scenario, "mislabeled results")
            detail = comparison(m, plan, info, location)
            info["diagnostics"] = detail
            rows[key][scenario] = info
    pairs = {
        s: [
            matched_changes(rows[a][s], rows[b][s]) for a, b in (("price", "rich"), ("leader", "guard"))
        ]
        for s in plan["scenarios"]
    }
    supplement = budget_checks(plan, folder, rows)
    exits = cashout.evaluate_exits(m, z, plan, folder, rows, supplement["results"])
    exit_checks = {}
    for key, samples in exits.items():
        reference = rows.get(key) or supplement["results"][key]
        matched = {s: dict(trials=q["trials"], full=reference[s]["full"]) for s, q in samples.items()}
        exit_checks[key] = overlap_checks(matched)
    return dict(
        benchmark=benchmark,
        rank_ic=ic,
        results=rows,
        pairs=pairs,
        overlap={k: overlap_checks(q) for k, q in rows.items()},
        cushion=supplement,
        goal_exit=dict(results=exits, overlap=exit_checks),
        open_risk=risk.compare(m, plan, folder, cashout.comparisons(plan), rows, supplement, exits),
        exit_stress={
            a["id"]: alternative(
                m, z, plan, a, rows[a["id"]]["standard"], folder / "accounts" / a["id"] / "standard"
            )
            for a in plan["strategies"]
        },
        schedule=[asdict(t) for t in [full, *trials]],
        study_only=True,
        broker_connection=False,
        execution_robust=[
            spec["id"]
            for spec in plan["strategies"]
            if all(q["summary"]["replicated"] for q in rows[spec["id"]].values())
        ],
    )


def paths(folder):
    """Read aligned, integer-fen NAVs from the original groups in an individual campaign."""
    with pq.ParquetFile(folder / "nav.parquet") as f:
        return f.read(columns=["trial", "date", "equity"]).to_pandas()
