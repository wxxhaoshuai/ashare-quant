"""Additional stability checks for continuous accounts, independent of main gates."""

import itertools
from datetime import date
from fractions import Fraction
from math import isclose, log1p, prod

import pandas as pd

from alpha.common import guard
from alpha.periods import annual as period_returns

_CAPITAL = 100_000_000
_MODES = ("standard", "double", "prefunded")
_PERIODS = {
    "validation": ("2021-12-31", "2022-01-04", "2024-12-31", ["2022", "2023", "2024"]),
    "recent": ("2024-12-31", "2025-01-02", "2026-12-11", ["2025", "2026"]),
}
_AMOUNTS = ("start_fen", "end_fen", "net_fen", "cost_fen")
_ATTRIBUTION = ("price_fen", "dividend_fen", "cost_fen", "net_fen")


def _marks(nav, sample):
    """Use the last observed equity of each ISO week, including partial weeks."""
    days = nav["dates"]
    anchor, first, last, years = _PERIODS[sample]
    guard(
        len(days) >= 2
        and days == sorted(set(days))
        and (days[0], days[1], days[-1]) == (anchor, first, last)
        and sorted({d[:4] for d in days[1:]}) == years,
        "账户日期、起始现金日或末期不符",
    )
    ends = {}
    for i, day in enumerate(days[1:], 1):
        stamp = date.fromisoformat(day)
        guard(
            stamp.isoformat() == day and stamp.weekday() < 5, "账户日期不是交易工作日"
        )
        ends[stamp.isocalendar()[:2]] = i
    return [0, *ends.values()]


def _annual(row, nav, base):
    """Check the integer ledger before converting ratios to display values."""
    curve = nav["arms"][row["arm"]][row["scenario"]]
    pnl = row["pnl"]
    guard(
        len(curve) == len(nav["dates"])
        and all(type(v) is int and v > 0 for v in curve)
        and curve[0] == _CAPITAL
        and all(type(row[k]) is int for k in _AMOUNTS)
        and row.get("days", len(curve) - 1) == len(curve) - 1
        and row["net_fen"] == curve[-1] - curve[0],
        "账户须以100万现金起步，净值须为正整数分并与净损益一致",
    )
    for item in pnl["by_year"]:
        guard(
            all(type(item[k]) is int for k in (*_AMOUNTS, "price_fen", "dividend_fen"))
            and item["cost_fen"] >= 0,
            "年度金额须为整数分且费用非负",
        )
    years = period_returns(row, nav)
    for k in _ATTRIBUTION:
        total = sum(y[k] for y in years)
        guard(
            k not in pnl or (type(pnl[k]) is int and pnl[k] == total),
            "年度归因合计不符",
        )
    for k in _AMOUNTS:
        guard(
            k not in pnl or (type(pnl[k]) is int and pnl[k] == row[k]),
            "账本汇总金额不符",
        )
    own = row["net_fen"] / _CAPITAL
    excess = (row["end_fen"] - base["end_fen"]) / _CAPITAL
    guard(
        isclose(row["total"], own, rel_tol=0, abs_tol=1e-12)
        and isclose(row["vs_price"], excess, rel_tol=0, abs_tol=1e-12),
        "累计收益或相对原价量差额与整数分不符",
    )
    for value, flag in (("open_dd", "open_within"), ("upper", "upper_within")):
        guard(
            type(row[flag]) is bool
            and (
                value not in row
                or (0 <= row[value] <= 1 and row[flag] == (row[value] <= 0.25))
            ),
            "回撤值与25%合格标志不符",
        )
    return years


def _moves(curve, marks):
    return [
        Fraction(curve[end], curve[start]) for start, end in itertools.pairwise(marks)
    ]


def _stress(nav, marks, arm):
    """Maximize exact wealth ratios, which have the same ordering as their logs."""
    path = nav["arms"][arm]["standard"]
    base = nav["arms"]["price"]["standard"]
    own = _moves(path, marks)
    benchmark = _moves(base, marks)
    edge = [a / b for a, b in zip(own, benchmark, strict=True)]
    total = prod(own)
    relative = prod(edge)
    guard(
        total == Fraction(path[-1], path[0])
        and relative == total / Fraction(base[-1], base[0]),
        "自然周复合无法还原期末净值或相对财富",
    )
    # list.index breaks exact ties by earliest week, including all-cash paths.
    best, best_edge = max(own), max(edge)
    after, edge_after = total / best - 1, relative / best_edge - 1
    days = nav["dates"]
    return {
        "weeks": len(own),
        "positive_weeks": sum(r > 1 for r in own),
        "winning_weeks": sum(r > 1 for r in edge),
        "best_week": days[marks[1 + own.index(best)]],
        "best_edge_week": days[marks[1 + edge.index(best_edge)]],
        "best_log": log1p(float(best - 1)),
        "best_edge_log": log1p(float(best_edge - 1)),
        "total": float(total - 1),
        "edge": float(relative - 1),
        "after_drop": float(after),
        "edge_after_drop": float(edge_after),
        "drop_week": after > 0 and edge_after > 0,
    }


def review(ledger, ids):
    """Return extra gates, all annual paths and standard-cost drop-week details."""
    mapping = {"price": "price", **ids}
    guard(
        "price" not in ids and len(set(mapping.values())) == len(mapping),
        "账户与因子映射重复或占用原价量",
    )
    records = ledger["accounts"]
    lookup = {(r["arm"], r["sample"], r["scenario"]): r for r in records}
    expected = {(a, s, m) for a in mapping.values() for s in _PERIODS for m in _MODES}
    guard(
        len(lookup) == len(records) and set(lookup) == expected,
        "账户场景缺失、重复或多出",
    )
    checks = {
        k: {
            "prefunded": True,
            "positive_years": 0,
            "winning_years": 0,
            "drop_week": True,
        }
        for k in ids
    }
    annual, stress = [], []
    for sample in _PERIODS:
        nav = ledger["nav"][sample]
        marks = _marks(nav, sample)
        for mode in _MODES:
            base = lookup["price", sample, mode]
            for factor, arm in mapping.items():
                row = lookup[arm, sample, mode]
                years = _annual(row, nav, base)
                if arm == "price":
                    reference = years
                for a, b in zip(years, reference, strict=True):
                    gap = Fraction(a["net_fen"], a["start_fen"]) - Fraction(
                        b["net_fen"], b["start_fen"]
                    )
                    annual.append(
                        {
                            "factor": factor,
                            "sample": sample,
                            "mode": mode,
                            **a,
                            "price": b["total"],
                            "difference": float(gap),
                        }
                    )
                    if mode == "standard" and arm != "price":
                        checks[factor]["positive_years"] += int(a["net_fen"] > 0)
                        checks[factor]["winning_years"] += int(gap > 0)
                if arm == "price":
                    continue
                check = checks[factor]
                if mode == "prefunded":
                    check["prefunded"] &= (
                        row["net_fen"] > 0
                        and row["end_fen"] > base["end_fen"]
                        and row["open_within"]
                        and row["upper_within"]
                    )
                if mode == "standard":
                    detail = _stress(nav, marks, arm)
                    stress.append({"factor": factor, "sample": sample, **detail})
                    check["drop_week"] &= detail["drop_week"]
    for check in checks.values():
        check["stable_extra"] = (
            check["prefunded"]
            and check["drop_week"]
            and check["positive_years"] >= 4
            and check["winning_years"] >= 4
        )
    return checks, pd.DataFrame(annual), pd.DataFrame(stress)
