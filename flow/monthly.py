"""Reporting only. Compare the same two published ledgers at each month's last close."""

from math import isclose, prod

import pandas as pd

from reconcile import checked

TRIALS = (
    ("price", "price", "high", "complete"),
    ("combined", "combined", "high", "complete"),
    ("learned", "combined", "learned", "full"),
)


def compare(dates, active_from, trial, reference):
    """Return-based wins and cash deltas have different denominators. Preserve both."""
    checked(
        len(dates) == len(trial) == len(reference)
        and len(dates) >= 2
        and list(dates) == sorted(set(dates))
        and dates[0][:7] < dates[1][:7]
        and active_from in dates[1:]
        and trial[0] == reference[0] > 0
        and min(trial + reference) > 0,
        "月度对照的初始权益或日期有误",
    )
    ends = [
        i
        for i in range(1, len(dates))
        if i == len(dates) - 1 or dates[i + 1][:7] != dates[i][:7]
    ]
    prev = 0
    rows = []
    for end in ends:
        a, b = int(trial[end]), int(reference[end])
        x, y = int(trial[prev]), int(reference[prev])
        first = dates[prev + 1]
        checked(
            not (first < active_from <= dates[end]),
            "月中才启用，须单独切段",
        )
        active = first >= active_from
        rate = a / x - 1.0
        base = b / y - 1.0
        # Use integer cross-products, including for unchanged pre-activation months.
        outcome = int(a * y > b * x) - int(a * y < b * x)
        rows.append(
            {
                "month": first[:7],
                "first": first,
                "last": dates[end],
                "sessions": end - prev,
                "active": active,
                "period_cutoff": end == len(dates) - 1,
                "trial_start_fen": x,
                "trial_end_fen": a,
                "reference_start_fen": y,
                "reference_end_fen": b,
                "trial_return": rate,
                "reference_return": base,
                "spread": rate - base,
                "delta_fen": (a - x) - (b - y),
                "comparison": outcome,
            }
        )
        prev = end
    used = [r for r in rows if r["active"]]
    total = sum(r["delta_fen"] for r in rows)
    checked(
        len(used) > 0
        and sum(r["sessions"] for r in rows) == len(dates) - 1
        and sum(r["delta_fen"] for r in used) == total == trial[-1] - reference[-1]
        and all(r["comparison"] == r["delta_fen"] == 0 for r in rows if not r["active"])
        and all(
            isclose(prod(1 + r[k] for r in rows), series[-1] / series[0], rel_tol=1e-12)
            for k, series in (("trial_return", trial), ("reference_return", reference))
        ),
        "逐月累计与原账户不符",
    )
    return {
        "months": len(used),
        "wins": sum(r["comparison"] > 0 for r in used),
        "losses": sum(r["comparison"] < 0 for r in used),
        "ties": sum(r["comparison"] == 0 for r in used),
        "first": used[0]["first"],
        "last": used[-1]["last"],
        "delta_fen": total,
        "by_year_fen": {
            year: sum(r["delta_fen"] for r in used if r["month"].startswith(year))
            for year in sorted({r["month"][:4] for r in used})
        },
        "rows": rows,
    }


def monthly(dates, equity, accounts):
    result = {}
    flat = []
    for pair, model, focus, control in TRIALS:
        result[pair] = {}
        for r in accounts:
            if r["model"] != model or r["pool"] != focus:
                continue
            mode = r["mode"]
            first = r["active_from"] if pair == "learned" else dates[1]
            trial = equity[model][focus][mode]
            ref = equity[model][control][mode]
            a = compare(dates, first, trial, ref)
            result[pair][mode] = a
            checked(
                isclose(
                    a["delta_fen"] / r["start_fen"],
                    r["vs_full" if pair == "learned" else "vs_complete"],
                    abs_tol=1e-12,
                ),
                "月度对比与期末差异不符",
            )
            for row in a["rows"]:
                flat.append(
                    {
                        "pair": pair,
                        "model": model,
                        "pool": focus,
                        "control": control,
                        "mode": mode,
                        **row,
                    }
                )
    return result, pd.DataFrame(flat)
