"""Independent checks of holdings, causal returns, industry strength and risk accounting."""

from collections import Counter, defaultdict
from copy import copy
from statistics import mean, median

import numpy as np

from growth.design import design
from growth.goals import calendar_trials
from growth.inputs import market
from growth.study import completed
from reconcile import checked
from regime.portfolio import check_reference, summarize
from regime.review import compare
from rotation.factors import build
from rotation.monitor import timely


def members(m, day, vintage):
    """Reconstruct trailing prices in units of the final close, never using cumulative factors."""
    p = m.panel
    t = p.t[day]
    names = m.universe.members(day, day)
    index = np.array([p.j[c] for c in names])
    ok = (
        p.active[t, index]
        & ~p.st[t, index]
        & (p.active[t - 59 : t + 1, index].sum(axis=0) >= m.cfg["min_active_60"])
        & (p.amount[t - 19 : t + 1, index].mean(axis=0) >= m.cfg["min_daily_amount_20"])
        & (p.c[t - 120 : t + 1, index] > 0).all(axis=0)
    )
    j = index[ok]
    ratios = p.prev[t - 59 : t + 1, j] / p.c[t - 59 : t + 1, j]
    checked(len(names) == 300 and (ratios > 0).all(), "missing stock or price")
    prior = np.cumprod(ratios[::-1], axis=0)
    above = (1 + prior[:59].sum(axis=0)) * (1 + 1e-12) < 60
    recent, earlier = 1 / prior[19] - 1, prior[19] / prior[59] - 1
    groups = defaultdict(dict)
    for idx, code in enumerate(p.codes[j]):
        groups[m.sectors[vintage][code]][code] = (
            float(recent[idx]),
            float(earlier[idx]),
            int(above[idx]),
        )
    return groups


def pool(group):
    now, previous, breadth = zip(*group.values(), strict=True)
    return median(now), median(previous), mean(breadth)


def manual_score(vector, rivals):
    weights = (0.4, 0.4, 0.2)
    return sum(
        w * mean(1 if a > b else (0.5 if a == b else 0) for b in col)
        for w, a, col in zip(weights, vector, zip(*rivals, strict=True), strict=True)
    )


def cut(m, day, plan, groups, week):
    prefix = copy(m)
    last = m.panel.t[day] + 1
    prefix.days = m.days[:last]
    prefix.panel = copy(m.panel)
    prefix.panel.t = {k: t for k, t in m.panel.t.items() if t < last}
    for key, value in vars(m.panel).items():
        if (
            isinstance(value, np.ndarray)
            and value.ndim == 2
            and len(value) == len(m.days)
        ):
            setattr(prefix.panel, key, value[:last].copy())
    prefix.sectors = {d: s for d, s in m.sectors.items() if d < day}
    prefix.index = m.index.loc[:day]
    rebuilt, peers, _ = build(prefix, day, plan)
    check_rows = [{k: v for k, v in r.items() if k != "previous"} for r in week["rows"]]
    checked(rebuilt["rows"] == check_rows, "future prices or classifications used")
    found = 0
    for r in check_rows:
        group = groups[r["name"]]
        rivals = [
            (a["recent"], a["earlier"], a["breadth"])
            for a in check_rows
            if a["name"] != r["name"]
        ]
        for c in group:
            others = {k: v for k, v in group.items() if k != c}
            vec = [round(x, 12) for x in pool(others)]
            val = manual_score(vec, rivals)
            checked(abs(val - peers[c]) < 1e-10, "own stock influenced peer ranking")
            found += 1
    checked(found == len(peers), "thin industry included")
    return found


def audit_week(m, week, previous, plan, cutoff=False):
    day = week["signal"]
    chosen = week["industry_date"]
    checked(
        timely(day, m.sectors) and chosen == max(d for d in m.sectors if d < day),
        "vintage mismatch",
    )
    groups = members(m, day, chosen)
    eligible = {k: v for k, v in groups.items() if len(v) >= 5}
    rows = week["rows"]
    checked(
        set(eligible) == {r["name"] for r in rows}
        and len(eligible) == len(rows)
        and len(groups) == week["industry_count"]
        and sum(map(len, groups.values())) == week["eligible"]
        and sum(map(len, eligible.values())) == week["covered"],
        "coverage mismatch",
    )
    vectors = {r["name"]: (r["recent"], r["earlier"], r["breadth"]) for r in rows}
    for r in rows:
        label = r["name"]
        group = eligible[label]
        checked(
            r["n"] == len(group)
            and r["above"] == sum(v[2] for v in group.values())
            and max(
                abs(x - y) for x, y in zip(pool(group), vectors[label], strict=True)
            )
            < 1e-10,
            "adjusted industry history inconsistent",
        )
        estimate = manual_score(
            vectors[label], [v for k, v in vectors.items() if k != label]
        )
        rank = 1 + sum(round(x["score"], 12) > round(r["score"], 12) for x in rows)
        checked(
            abs(estimate - r["score"]) < 1e-10
            and rank == r["rank"]
            and previous.get(label) == r["previous"],
            "inconsistent score or prior rank",
        )
    checked(
        [x["rank"] for x in rows] == sorted(x["rank"] for x in rows), "out of order"
    )
    n = cut(m, day, plan, groups, week) if cutoff else 0
    return set(groups), n


def audit(study, spec):
    plan = design()
    m = market()
    _, reference, _ = completed()
    dates = study["dates"]
    checked(
        study["simulation_only"]
        and study["id"] == spec["id"]
        and dates[-1] == "2024-12-31"
        and m.index.loc[dates[0] :, "H00300"].index.tolist() == dates
        and [round(x * 100) for x in m.index.loc[dates[0] :, "H00300"]]
        == study["benchmark"],
        "changed period or reference index",
    )
    hist = study["history"]
    checked(
        len(hist) == len({r["execute"] for r in hist}) == 408
        and [r["signal"] for r in hist] == sorted(r["signal"] for r in hist),
        "weekly schedule",
    )
    pos = {d: i for i, d in enumerate(dates)}
    previous = {}
    count = Counter()
    sectors = set()
    trunc = []
    for i, week in enumerate(hist):
        day = week["signal"]
        checked(dates[pos[day] + 1] == week["execute"], "signal does not precede trade")
        names, n = audit_week(
            m, week, previous, spec, cutoff=i in (0, len(hist) // 2, len(hist) - 1)
        )
        previous = {r["name"]: r["rank"] for r in week["rows"]}
        sectors.update(names)
        if n:
            count["leave_one_out"] += n
            trunc.append(day)
        count["sectors"] += len(previous)
    count["unique"] = len(sectors)
    full, trials = calendar_trials(dates, plan)
    checked(
        len(trials) == 73 and set(study["result"]) == set(spec["arms"]), "study scope"
    )
    for arm, scenarios in study["result"].items():
        checked(set(scenarios) == set(spec["scenarios"]), "missing scenario")
        for key, pair in scenarios.items():
            checked(set(pair) == set(spec["modes"]), "missing control")
            compare(pair["rotation"], pair["original"])
            for mode, panel in pair.items():
                main = panel["full"]
                path = panel["path"]
                proof = panel["proof"]
                count.update(proof)
                checked(
                    len(path) == len(dates)
                    and path[0] == main["start_fen"]
                    and path[-1] == main["end_fen"]
                    and min(path) > 0
                    and len(panel["weekly"]) == 408
                    and proof["accounts"] == 74
                    and proof["max_difference_fen"] == 0
                    and summarize(panel["trials"]) == panel["summary"],
                    "balance or summary check",
                )
                for x, w in zip(panel["weekly"], hist, strict=True):
                    held = x["amounts"]
                    leaders = sum(
                        held.get(r["name"], 0) for r in w["rows"] if r["rank"] <= 3
                    )
                    checked(
                        x["day"] == w["execute"]
                        and x["nav"] == path[pos[x["day"]]]
                        and 0 <= x["market"] == sum(held.values()) <= x["nav"]
                        and all(v >= 0 for v in held.values())
                        and x["leaders"] == leaders
                        and 0 <= x["target"] <= 1,
                        "industry weight mismatch",
                    )
                for i, (r, q) in enumerate(
                    zip([main, *panel["trials"]], [full, *trials], strict=True)
                ):
                    marks = r["risk"]
                    checked(
                        (r["key"], r["anchor"], r["first"], r["last"], r["fixed"])
                        == (q.key, q.anchor, q.first, q.last, q.fixed)
                        and r["start_fen"] == plan["capital_cny"] * 100
                        and abs(r["end_fen"] / r["start_fen"] - 1 - r["total"]) < 1e-12
                        and 0
                        <= r["drawdown"]
                        <= marks["drawdown"] + 1e-12
                        <= marks["upper"] + 2e-12
                        and marks["within"]
                        == (4 * marks["low_fen"] >= 3 * marks["high_fen"])
                        and marks["upper_within"] == (marks["upper"] <= 0.25)
                        and r["qualified"]
                        == (
                            i > 0
                            and r["end_fen"] >= 2 * r["start_fen"]
                            and marks["within"]
                        )
                        and r["conservative"]
                        == (
                            i > 0
                            and r["end_fen"] >= 2 * r["start_fen"]
                            and marks["upper_within"]
                        ),
                        "risk or two-year goal mismatch",
                    )
                    if mode == "original":
                        check_reference(r, reference, arm, key, i)
    checked(count["accounts"] == 888 and len(trunc) == 3, "incomplete audit")
    return {**count, "truncations": trunc}
