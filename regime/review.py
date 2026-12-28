"""Independent date, indicator, generalization and portfolio checks for published results."""

from collections import Counter
from statistics import mean, median, stdev

import numpy as np

from features import Market
from growth.design import design
from growth.goals import calendar_trials
from growth.inputs import market
from reconcile import checked
from regime import portfolio, probe


def observed_again(m, row, spec):
    """Rebuild each breadth vote with backward adjacent close/preclose ratios, not V2 factors."""
    p = m.panel
    d = row["signal"]
    t = p.t[d]
    cols = np.array([p.j[c] for c in m.universe.members(d, d)])
    valid = (
        p.active[t, cols]
        & ~p.st[t, cols]
        & (p.active[t - 59 : t + 1, cols].sum(axis=0) >= m.cfg["min_active_60"])
        & (p.amount[t - 19 : t + 1, cols].mean(axis=0) >= m.cfg["min_daily_amount_20"])
        & (p.c[t - 120 : t + 1, cols] > 0).all(axis=0)
    )
    cols = cols[valid]
    # Express the previous 59 adjusted closes as multiples of the final adjusted close.
    ratios = p.prev[t - 58 : t + 1, cols] / p.c[t - 58 : t + 1, cols]
    checked((ratios > 0).all(), "missing previous close")
    prior = np.cumprod(ratios[::-1], axis=0)
    above = int(((1 + prior.sum(axis=0)) / 60 * (1 + 1e-12) < 1).sum())
    checked((above, len(cols)) == (row["above"], row["eligible"]), "different market breadth " + d)
    x = m.index.loc[:d, "000300"].tail(120).tolist()
    daily = [x[i] / x[i - 1] - 1 for i in range(100, 120)]
    values = {
        "level": x[-1],
        "mean": mean(x),
        "high": max(x[-60:]),
        "change": x[-1] / x[-21] - 1,
        "vol": stdev(daily) * 244**0.5,
        "drop": 1 - x[-1] / max(x[-60:]),
        "gap": x[-1] / mean(x) - 1,
        "breadth": above / len(cols),
    }
    checked(all(abs(v - row[k]) < 1e-10 for k, v in values.items()), "index cross-check " + d)
    side = "mixed"
    if x[-1] > mean(x) and x[-1] > x[-21] and above * 5 >= len(cols) * 3:
        side = "rise"
    if x[-1] < mean(x) and x[-1] < x[-21] and above * 5 <= len(cols) * 2:
        side = "fall"
    if 10 * round(x[-1] * 100) <= 9 * round(max(x[-60:]) * 100) or (
        20 * round(x[-1] * 100) <= 19 * round(x[-21] * 100) and values["vol"] >= 0.30
    ):
        side = "stress"
    checked(
        side == row["state"] and spec["states"][side]["cap"] == row["cap"], "different state " + d
    )


def check_probe(rows, diagnostic, m, spec):
    """Drop future rows and price data, then refit up to three different cutoffs."""
    idx = m.index["000300"]
    checked(len(rows) == len(diagnostic), "missing forecasts")
    for i, (r, z) in enumerate(zip(rows, diagnostic, strict=True)):
        d = r["signal"]
        completed = [a for a in diagnostic[:i] if a["end"] and a["end"] <= d]
        checked(
            z["signal"] == d
            and z["trained"] == len(completed)
            and z["through"] == (completed[-1]["end"] if completed else None),
            "wrong training cutoff",
        )
        if z["prediction"] is not None:
            checked(
                len(completed) >= 104
                and 0 <= z["prediction"] <= 1
                and z["naive"] == mean(a["event"] for a in completed),
                "unmatched prior",
            )
        path = idx.loc[d:].iloc[:21]
        if len(path) == 21:
            event = int(20 * round(path.min() * 100) <= 19 * round(path.iloc[0] * 100))
            checked(z["event"] == event and z["end"] == path.index[-1], "changed drawdown outcome")
        else:
            checked(
                z["event"] is None and z["end"] is None and z["forward"] is None, "immature event"
            )
    first = next(i for i, x in enumerate(diagnostic) if x["prediction"] is not None)
    dates = []
    for i in [first, len(rows) // 2, len(rows) - 1]:
        d = rows[i]["signal"]
        test = probe.estimates(rows[: i + 1], idx.loc[:d], spec["probe"])
        for x, y in zip(test, diagnostic[: i + 1], strict=True):
            checked(
                all(x[k] == y[k] for k in ("trained", "through", "prediction", "naive")),
                "forecast changed on truncation",
            )
        dates.append(d)
    return dates


def check_series(study, spec, sample):
    m = market()
    rows = study["weeks"]
    for r in rows:
        observed_again(m, r, spec)
        checked(m.days[m.panel.t[r["signal"]] + 1] == r["execute"], "bad opening lag")
    checked(
        study["dates"] == m.index.loc["2016-12-30":].index.tolist()
        and study["benchmark"] == [round(x * 100) for x in m.index.loc["2016-12-30":, "H00300"]],
        "benchmark mismatch",
    )
    cuts = check_probe(rows, study["diagnostic"], m, spec)
    checked(probe.scores(study["diagnostic"]) == study["scores"], "invalid loss score")
    observed_again(Market("all"), sample, spec)
    return {"checked_states": len(rows), "truncations": cuts, "sample": sample["signal"]}


def compare(a, b):
    """Effect of a vs b for the exact same starting months."""
    pairs = list(zip(a["trials"], b["trials"], strict=True))
    checked(all(x["key"] == y["key"] for x, y in pairs), "unpaired starts")
    deltas = [x["total"] - y["total"] for x, y in pairs]
    return {
        "better": sum(v > 0 for v in deltas),
        "worse": sum(v < 0 for v in deltas),
        "smaller_drop": sum(x["risk"]["drawdown"] < y["risk"]["drawdown"] for x, y in pairs),
        "both": sum(
            x["total"] > y["total"] and x["risk"]["drawdown"] < y["risk"]["drawdown"]
            for x, y in pairs
        ),
        "median_delta": median(deltas),
        "extra_profit_fen": a["full"]["end_fen"] - b["full"]["end_fen"],
        "delta_dd": a["full"]["risk"]["drawdown"] - b["full"]["risk"]["drawdown"],
        "gained": sum(x["qualified"] and not y["qualified"] for x, y in pairs),
        "lost": sum(not x["qualified"] and y["qualified"] for x, y in pairs),
    }


def portfolios(study, spec):
    plan = design()
    full, trials = calendar_trials(study["dates"], plan)
    counts = Counter()
    checked(
        set(study["result"]) == set(spec["arms"])
        and len(trials) == 73
        and study["simulation_only"]
        and study["dates"][-1] == plan["last"],
        "wrong study content",
    )
    for panel in study["result"].values():
        checked(set(panel) == set(spec["scenarios"]), "scenarios missing")
        for treatments in panel.values():
            checked(set(treatments) == set(spec["modes"]), "treatments missing")
            for mode, data in treatments.items():
                counts.update(data["proof"])
                weekly = data["weekly"]
                main = data["full"]
                checked(
                    data["summary"] == portfolio.summarize(data["trials"])
                    and len(data["path"]) == len(study["dates"])
                    and data["path"][0] == main["start_fen"] == 100000000
                    and data["path"][-1] == main["end_fen"]
                    and len(weekly) == len(study["weeks"]) == 408,
                    "inconsistent account",
                )
                for w, r in zip(weekly, study["weeks"], strict=True):
                    checked(
                        w["day"] == r["execute"]
                        and 0 <= w["actual"] <= 1
                        and w["target"]
                        == min(w["budget"], portfolio.ceiling(mode, r["state"], spec)),
                        "wrong portfolio schedule",
                    )
                for row, q in zip([main, *data["trials"]], [full, *trials], strict=True):
                    marks = row["risk"]
                    checked(
                        q.key == row["key"]
                        and q.first == row["first"]
                        and q.last == row["last"]
                        and q.fixed == row["fixed"]
                        and row["start_fen"] == 100000000
                        and 0
                        <= row["drawdown"]
                        <= marks["drawdown"] + 1e-12
                        <= marks["upper"] + 2e-12
                        and marks["within"] == (4 * marks["low_fen"] >= 3 * marks["high_fen"])
                        and row["qualified"]
                        == (q.key != "full" and row["end_fen"] >= 200000000 and marks["within"]),
                        "bad goal or risk",
                    )
                compare(data, treatments["off"])
    checked(counts["accounts"] == 1332 and counts["max_difference_fen"] == 0, "incomplete accounts")
    return dict(counts)
