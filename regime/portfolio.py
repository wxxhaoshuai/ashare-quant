"""Weekly overlay on unchanged V2 ranking, matching, actions, fees and drawdown sizing."""

from collections import Counter
from dataclasses import replace
from statistics import median

from backtest import SCENARIOS, freeze
from growth import peaks, risk
from growth.cashout import disjoint_starts
from growth.cushion import limit
from growth.goals import calendar_trials
from growth.trade import measure, prepare, reconcile
from ledger import Ledger
from reconcile import checked
from reserved import convert


def ceiling(mode, state, spec):
    if mode == "off":
        return 0.98
    if mode == "flat":
        return spec["control_cap"]
    checked(mode == "on", "unknown risk switch")
    return spec["states"][state]["cap"]


def simulate(m, prepared, plan, arm, scenario, trial, by_day, mode, spec):
    """Freeze at the prior close. The new open can only affect later sizing."""
    context, weeks, changes = prepared
    a = Ledger(context.cfg, *SCENARIOS[scenario])
    a.day = trial.anchor
    equity = peak = a.cash
    target = a.cash * plan["goal"]["multiple"]
    exiting = False
    schedule = []
    p = m.panel
    for t in range(p.t[trial.first], p.t[trial.last] + 1):
        day = m.days[t]
        orders = []
        if day in weeks:
            rows, _ = weeks[day]
            obs = by_day[day]
            checked(
                obs["signal"] == a.day == m.days[t - 1] and obs["execute"] == day, "signal timing"
            )
            exiting = exiting or (trial.key != "full" and equity >= target)
            budget = limit(equity, peak, plan["exposure"]["max"], plan["goal"]["max_drawdown"])
            cap = ceiling(mode, obs["state"], spec)
            context.cfg["max_weight"] = 0.0 if exiting else min(budget, cap)
            orders, basket, decision = freeze(context, a, rows, "buffered", equity)
            checked(len(basket) == arm["n"] and decision["signal"] == a.day, "selection mismatch")
            decision.update(prior_peak=peak, exiting=exiting, budget=budget, cap=cap)
            schedule.append(decision)
        a.begin(day, m.actions.get(day, ()))
        merger = changes.get(day)
        if merger:
            convert(a, merger)
        opening = peaks.before_trading(a, p, t)
        peak = max(peak, opening)
        if day in weeks:
            decision["opening"] = opening
        for order in orders:
            if merger and order.code == merger["old"]:
                order = replace(order, reason="converted")
            a.trade(order, p.bars(t, order.code))
        equity = a.close({c: p.close(t, c) for c in a.holdings}, m.industry(day))
        peak = max(equity, peak)
    return dict(
        nav=a.nav, holdings=a.positions, orders=a.orders, distributions=a.flows, schedule=schedule
    )


def audit(m, book, plan, trial, scenario, mode, by_day, spec):
    """Rebuild pre-trade wealth from end-of-day shares at the open plus paid fees."""
    proof = reconcile(m, book, scenario)
    info = measure(m, book, plan, trial)
    marks = risk.one_book(m, plan, info, book)
    schedule = {w["date"]: w for w in book["schedule"]}
    checked(
        list(schedule) == [d for d in by_day if trial.first <= d <= trial.last],
        "missing or unexpected weekly decision",
    )
    p = m.panel
    openings = Counter()
    for h in book["holdings"]:
        d = h["date"]
        openings[d] += h["shares"] * int(p.o[p.t[d], p.j[h["code"]]])
    for o in book["orders"]:
        d = o["date"]
        checked(d in schedule and o["signal"] == p.days[p.t[d] - 1], "order timing")
        openings[d] += o["commission"] + o["transfer"] + o["stamp"] + o["impact"]
        if schedule[d]["exiting"]:
            checked(o["requested"] < 0 and o["filled"] <= 0, "unexpected re-entry")
    prior = peak = plan["capital_cny"] * 100
    exit_day = None
    for day in book["nav"]:
        d = day["date"]
        gross_open = openings[d] + day["cash"] + day["receivable"]
        if d in schedule:
            w = schedule[d]
            if (
                trial.key != "full"
                and prior >= info["start_fen"] * plan["goal"]["multiple"]
                and not exit_day
            ):
                exit_day = d
            base = min(0.98, max(0, 4 - 3 * peak / prior))
            cap = {"off": 0.98, "flat": spec["control_cap"], "on": by_day[d]["cap"]}[mode]
            checked(
                (w["prior_peak"], w["prior_equity"], w["opening"]) == (peak, prior, gross_open)
                and w["exiting"] == bool(exit_day)
                and abs(w["budget"] - base) < 1e-12
                and w["cap"] == cap
                and abs(w["exposure"] - (0 if exit_day else min(base, cap))) < 1e-12,
                "position cap or account high-water mismatch",
            )
        prior = day["equity"]
        peak = max(peak, prior, gross_open)
    last = book["nav"][-1]
    result = dict(
        **info,
        risk=marks,
        exit_day=exit_day,
        cash_goal=bool(
            exit_day
            and not last["market"]
            and last["cash"] >= 2 * info["start_fen"]
            and marks["within"]
        ),
        cap_weeks=sum(not w["exiting"] and w["cap"] < w["budget"] for w in schedule.values()),
        qualified=bool(info.get("doubled") and marks["within"]),
        conservative=bool(info.get("doubled") and marks["upper_within"]),
    )
    return result, proof


def check_reference(row, study, key, scenario, i):
    """Compare every control against the original exit or continuous statement, to the fen."""
    exits = study["goal_exit"]["results"][key][scenario]
    entry = study["cushion"]["results"][key][scenario]["full"] if not i else exits["trials"][i - 1]
    detail = exits["details"].get(row["key"], {})
    marks = detail.get("risk", study["open_risk"][key][scenario]["marks"][row["key"]])
    checked(
        all(row[k] == v for k, v in entry.items())
        and row["risk"] == marks
        and row["exit_day"] == detail.get("date"),
        f"V2 mismatch {key} {row['key']}",
    )


def summarize(rows):
    hits = [r["key"] for r in rows if r["qualified"]]
    return dict(
        n=len(rows),
        hits=hits,
        disjoint=disjoint_starts(hits),
        cash_hits=sum(r["cash_goal"] for r in rows),
        conservative=sum(r["conservative"] for r in rows),
        fixed_hits=sum(r["fixed"] and r["qualified"] for r in rows),
        losses=sum(r["total"] < 0 for r in rows),
        median=median(r["total"] for r in rows),
        breaches=sum(not r["risk"]["within"] for r in rows),
        worst=min(rows, key=lambda r: r["total"])["key"],
        best=max(rows, key=lambda r: r["total"])["key"],
    )


def campaign(m, prepared, plan, arm, scenario, by_day, mode, spec, study):
    full, trials = calendar_trials(m.days, plan)
    rows = []
    totals = Counter()
    for i, trial in enumerate([full, *trials]):
        book = simulate(m, prepared, plan, arm, scenario, trial, by_day, mode, spec)
        row, proof = audit(m, book, plan, trial, scenario, mode, by_day, spec)
        if mode == "off":
            check_reference(row, study, arm["id"], scenario, i)
        if not i:
            path = [row["start_fen"], *(d["equity"] for d in book["nav"])]
            picks = {r["date"]: r for r in book["nav"]}
            weekly = [
                dict(
                    day=w["date"],
                    budget=w["budget"],
                    target=w["exposure"],
                    actual=picks[w["date"]]["market"] / picks[w["date"]]["equity"],
                    opening=w["opening"],
                )
                for w in book["schedule"]
            ]
        rows.append(row)
        totals.update({k: proof[k] for k in ("days", "orders", "max_difference_fen")})
    main = rows.pop(0)
    return dict(
        full=main,
        trials=rows,
        summary=summarize(rows),
        weekly=weekly,
        path=path,
        proof=dict(totals, accounts=len(rows) + 1),
    )


def experiments(m, z, plan, spec, history, study):
    by_day = {w["execute"]: w for w in history}
    arms = {a["id"]: a for a in peaks.arms(plan)}
    checked(
        list(by_day) == z.execute.unique().tolist() and plan["scenarios"] == spec["scenarios"],
        "unexpected calendar or scenarios",
    )
    result = {}
    for key in spec["arms"]:
        prepared = prepare(m, z, arms[key])
        result[key] = {}
        for scenario in spec["scenarios"]:
            result[key][scenario] = {}
            for mode in spec["modes"]:
                out = campaign(m, prepared, plan, arms[key], scenario, by_day, mode, spec, study)
                result[key][scenario][mode] = out
                print(
                    key, scenario, mode, "核对完成", out["proof"]["accounts"], "个账户", flush=True
                )
    return result
