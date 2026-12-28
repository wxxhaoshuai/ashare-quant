"""Can a weekly attempt to exit after reaching 2x retain the gain after costs?

This is a post-hoc sensitivity, applied to all arms. The original continuous
risk veto stays visible. No exit is assumed at the signal price.
"""

from collections import Counter
from datetime import datetime

import pandas as pd

from growth import HERE, OUT, cushion, peaks, risk
from growth.audit import validate_book
from growth.design import RECORD, design, load
from growth.goals import calendar_trials, summary
from growth.trade import TABLES, prepare, read_account, simulate
from ingest import SHANGHAI, sha, write_json
from reconcile import checked

DETAIL = HERE / "goal_exit.json"
RECEIPT = OUT / "exit-registration.json"


def groups(plan, *, record=False):
    cfg = load(DETAIL)
    cases = {"accounts": plan["strategies"], "cushion": cushion.arms(plan)}
    checked(
        list(cases) == cfg["groups"] and plan["scenarios"] == cfg["scenarios"],
        "unexpected target-exit experiment",
    )
    spec = dict(
        config=cfg,
        rule=sha(DETAIL),
        main=sha(RECORD),
        supplement=sha(cushion.RECEIPT),
        methods={k: [a["id"] for a in arms] for k, arms in cases.items()},
    )
    if record:
        if RECEIPT.exists():
            raise FileExistsError("exit study already registered")
        write_json(RECEIPT, dict(created=datetime.now(SHANGHAI).isoformat(timespec="seconds"), **spec))
    r = load(RECEIPT)
    checked(r == {"created": r["created"], **spec}, "target-exit design changed")
    return cases


def comparisons(plan):
    return {**groups(plan), "peaks": peaks.arms(plan)}


def triggers(schedule, target):
    """Return the first *eligible weekly* signal and next session for each two-year book."""
    checked(
        schedule.signal.lt(schedule.date).all() and not schedule.duplicated(["trial", "date"]).any(),
        "invalid decision dates",
    )
    eligible = schedule.loc[schedule.trial.ne("full") & schedule.prior_equity.ge(target)]
    first = eligible.sort_values("date").drop_duplicates("trial")
    return {r.trial: (r.signal, r.date) for r in first.itertuples()}


def disjoint_starts(keys, months=24):
    """For equal-duration windows, earliest finish first maximizes the non-overlapping set."""
    checked(len(keys) == len(set(keys)) and months > 0, "invalid overlapping trials")
    result = []
    end = None
    for k in sorted(keys):
        start = pd.Period(k, freq="M")
        checked(str(start) == k, "invalid start month")
        if end is None or start >= end:
            result.append(k)
            end = start + months
    return result


def replay_exit(m, prepared, plan, arm, scenario, trial, folder, trigger):
    signal, day = trigger
    original = read_account(folder, trial.key)
    target = plan["goal"]["multiple"] * plan["capital_cny"] * 100
    close = {w["date"]: w["equity"] for w in original["nav"]}
    close[trial.anchor] = plan["capital_cny"] * 100
    # Verify the first trigger independently from closing marks, not schedule amounts.
    known = next((w["signal"], w["date"]) for w in original["schedule"] if close[w["signal"]] >= target)
    checked(known == trigger and m.days[m.panel.t[signal] + 1] == day, "late or anticipatory exit")
    actual = simulate(m, prepared, plan, arm, scenario, trial, goal_exit=True)
    proof, info = validate_book(m, plan, trial, arm, actual, scenario, exit_on=day)
    for name in TABLES:
        before = [r for r in original[name] if r["date"] < day]
        after = [r for r in actual[name] if r["date"] < day]
        checked(before == after, f"account changed before exit signal: {trial.key}/{name}")
    sales = [r for r in actual["orders"] if r["date"] >= day]
    checked(all(r["requested"] < 0 and r["filled"] <= 0 for r in sales), "re-entry after exit")
    checked(
        all(r["target_value"] == 0 for r in actual["targets"] if r["date"] >= day),
        "positive exposure after exit",
    )
    nav = [r for r in actual["nav"] if r["date"] >= day]
    checked(
        nav
        and nav[0]["date"] == day
        and all(r["equity"] == r["market"] + r["cash"] + r["receivable"] for r in nav),
        "exit daily balance",
    )
    flat = next((r["date"] for r in nav if not r["positions"]), None)
    detail = dict(
        signal=signal,
        date=day,
        prior_fen=close[signal],
        flat=flat,
        remaining=nav[-1]["positions"],
        end_cash_fen=nav[-1]["cash"],
        end_market_fen=nav[-1]["market"],
        end_pending_fen=nav[-1]["receivable"],
        sale_attempts=len(sales),
        sale_rejections=sum(not r["filled"] for r in sales),
        exit_cost_fen=sum(r[k] for r in sales for k in ("impact", "stamp", "transfer", "commission")),
        orders=sales,
        risk=risk.one_book(m, plan, info, actual),
        daily=[r["equity"] for r in nav],
        proof=proof,
    )
    return info, detail


def compare(m, prepared, plan, arm, scenario, reference, folder):
    _, trials = calendar_trials(m.days, plan)
    schedule = pd.read_parquet(
        folder / "schedule.parquet", columns=["trial", "signal", "date", "prior_equity"]
    )
    checked(set(schedule.trial) == {t.key for t in trials} | {"full"}, "missing trigger schedule")
    target = plan["goal"]["multiple"] * plan["capital_cny"] * 100
    picked = triggers(schedule, target)
    rows, details = [], {}
    totals = Counter()
    for trial, r in zip(trials, reference["trials"], strict=True):
        key = trial.key
        checked(key == r["key"], "mismatched cash restart")
        if key in picked:
            candidate, extra = replay_exit(m, prepared, plan, arm, scenario, trial, folder, picked[key])
            checked(
                candidate["touch"] == r["touch"] and r["touch"] <= extra["signal"],
                "exit test changed time of first crossing",
            )
            details[key] = extra
            totals.update(extra["proof"])
        else:
            # No decision changes. Use the already verified complete ledger without a second run.
            candidate = r
        rows.append(candidate)
    checked(len(details) == len(picked) and not totals["max_difference_fen"], "incomplete exit test")
    pairs = list(zip(reference["trials"], rows, strict=True))
    info = summary(rows, reference["full"])
    return dict(
        strategy=arm["id"],
        scenario=scenario,
        original_full_dd=reference["full"]["drawdown"],
        trials=rows,
        details=details,
        summary=info,
        checks=dict(totals),
        triggered=len(picked),
        distinct=disjoint_starts([r["key"] for r in rows if r["hit"]], plan["goal"]["months"]),
        unchanged=len(rows) - len(picked),
        remaining=sum(v["remaining"] > 0 for v in details.values()),
        gained=[r["key"] for prior, r in pairs if not prior["hit"] and r["hit"]],
        lost=[r["key"] for prior, r in pairs if prior["hit"] and not r["hit"]],
        ended_below=sum(r["key"] in details and r["end_fen"] < target for r in rows),
        closed_cash_wins=sum(
            r["hit"]
            and r["key"] in details
            and details[r["key"]]["end_cash_fen"] >= target
            and not details[r["key"]]["remaining"]
            for r in rows
        ),
    )


def evaluate_exits(m, z, plan, folder, main, extra):
    out = {}
    for group, specs in comparisons(plan).items():
        sources = main if group == "accounts" else extra
        for spec in specs:
            key = spec["id"]
            prepared = prepare(m, z, spec)
            out[key] = {}
            for scenario in plan["scenarios"]:
                loc = folder / group / key / scenario
                out[key][scenario] = compare(
                    m, prepared, plan, spec, scenario, sources[key][scenario], loc
                )
    return out


if __name__ == "__main__":
    print(list(groups(design(), record=True)), sha(RECEIPT))
