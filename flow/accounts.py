"""Replay every score through the same V2 peaks_price execution and audit rules."""

from bisect import bisect_left
from collections import Counter
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
from pandas.api.types import is_float_dtype, is_integer_dtype

from features import weekly_indices
from growth import HERE, peaks, risk
from growth.audit import validate_book
from growth.design import design, load
from growth.goals import Trial, calendar_trials
from growth.model import score_times
from growth.trade import simulate
from ingest import ROOT
from reconcile import checked
from regime.portfolio import check_reference

BASE = "peaks_price"
FIELDS = ("t", "j", "code", "signal", "execute", "industry")


def _calendar(m, plan, recent):
    if recent:
        start, last = m.cfg["reserved"]
        checked(
            (start, last) == ("2025-01-01", "2026-12-11") and m.days[-1] == last,
            "近期日期范围不符",
        )
        first = bisect_left(m.days, start)
        checked(first > 0 and m.days[first - 1] == plan["last"], "近期缺少期初收盘日")
        full = Trial("full", m.days[first - 1], m.days[first], last, False)
        times = [t for t in weekly_indices(m.days) if t + 1 >= first]
        trials = []
    else:
        checked(m.days[-1] == plan["last"], "开发段行情范围不符")
        full, trials = calendar_trials(m.days, plan)
        checked(len(trials) == 73, "开发段的完整两年窗口数量不符")
        times = score_times(m)
    ref = m.index.loc[full.anchor : full.last, "H00300"]
    checked(
        ref.index.tolist() == m.days[m.panel.t[full.anchor] :] and (ref > 0).all(),
        "全收益基准不完整",
    )
    return full, trials, times


def _prepare(m, z, key, plan, arm, times, recent):
    """Retain the old ledger's informational fields without requiring future labels."""
    checked(
        key not in FIELDS and {*FIELDS, key} <= set(z) and z.columns.is_unique,
        "评分列缺失或重复",
    )
    checked(
        is_integer_dtype(z.t)
        and is_integer_dtype(z.j)
        and z.t.is_monotonic_increasing
        and z.t.unique().tolist() == times,
        "缺失或错序的调仓周",
    )
    checked(
        (is_float_dtype(z[key]) or is_integer_dtype(z[key]))
        and np.isfinite(z[key].to_numpy(dtype=float)).all(),
        "存在无效评分",
    )
    p = m.panel
    checked(
        z.j.between(0, len(p.codes) - 1).all()
        and np.array_equal(z.code.to_numpy(), p.codes[z.j.to_numpy()]),
        "行情列编号与代码不一致",
    )
    cfg = plan["exposure"]
    idx = m.index["000300"]
    strong = idx >= idx.rolling(cfg["index_days"]).mean()
    vol = idx.pct_change(fill_method=None).rolling(cfg["vol_days"]).std() * np.sqrt(
        cfg["annual_sessions"]
    )
    weeks = {}
    for t, week in z[[*FIELDS, key]].groupby("t", sort=False):
        signal, day = m.days[t : t + 2]
        checked(
            week.signal.eq(signal).all()
            and week.execute.eq(day).all()
            and week.code.is_unique
            and len(week) >= arm["n"],
            "调仓日期或股票名单不符",
        )
        industries = m.industry(signal)
        checked(
            week.industry.tolist() == [industries.get(c, "") for c in week.code],
            "信号日行业不符",
        )
        # Same causal descriptors as growth.model. Only equity and the prior high
        # determine the peaks budget. Do not log invented market states.
        j = week.j.to_numpy()
        past = p.c[t - 59 : t + 1, j] * p.factor[t - 59 : t + 1, j]
        checked((past > 0).all() and np.isfinite(vol[signal]), "缺少信号日历史行情")
        breadth = float(np.mean(past[-1] >= past.mean(axis=0)))
        rows = week.drop(columns="j").rename(columns={key: "buffered"})
        weeks[day] = (rows, (bool(strong[signal]), breadth, float(vol[signal])))
    context = SimpleNamespace(
        cfg=dict(
            m.cfg,
            positions=arm["n"],
            max_names_per_industry=arm["group"],
            keep_rank=arm["keep"],
            no_trade_band=arm["band"],
        ),
        panel=p,
        universe=m.universe,
        days=m.days,
    )
    changes = load(ROOT / "conversions.json" if recent else HERE / "merger.json")
    by_day = {x["effective"]: x for x in changes}
    checked(len(changes) == len(by_day) and set(by_day) <= set(m.days), "换股日历异常")
    return context, weeks, by_day


def _check_conversions(m, trial, book, changes):
    """Confirm both conversion legs from the preceding close, independently of fills."""
    prior = {
        m.days[m.panel.t[day] - 1]: change
        for day, change in changes.items()
        if trial.first <= day <= trial.last
    }
    expected = []
    if prior:
        for mark in book["holdings"]:
            change = prior.get(mark["date"])
            if change and mark["code"] == change["old"]:
                qty = mark["shares"]
                due = int(qty * Decimal(change["ratio"]))
                for leg, code, n in (
                    ("out", change["old"], -qty),
                    ("in", change["new"], due),
                ):
                    expected.append(
                        (
                            change["effective"],
                            "conversion_" + leg,
                            code,
                            n,
                            change["tradeable"],
                        )
                    )
    observed = [
        (f["date"], f["kind"], f["code"], f["delta"], f["listed"])
        for f in book["distributions"]
        if f["kind"] != "distribution"
    ]
    checked(observed == expected, "换股数量或上市日期不符")


def campaign(m, z, key, scenario, *, recent=False, ref=None):
    """Restart from cash in each segment. Only complete rolling trials take profits."""
    plan = design()
    checked(
        scenario in plan["scenarios"]
        and m.cfg["capital_cny"] == plan["capital_cny"] == 1_000_000,
        "成本或期初资金不符",
    )
    arm = next(a for a in peaks.arms(plan) if a["id"] == BASE)
    arm = {**arm, "id": f"peaks_{key}", "signal": key}
    full, trials, times = _calendar(m, plan, recent)
    prepared = _prepare(m, z, key, plan, arm, times, recent)
    target = plan["capital_cny"] * 100 * plan["goal"]["multiple"]
    proofs = Counter()
    rows = []
    for i, trial in enumerate([full, *trials]):
        book = simulate(m, prepared, plan, arm, scenario, trial, goal_exit=bool(i))
        exit_day = next(
            (w["date"] for w in book["schedule"] if i and w["prior_equity"] >= target),
            None,
        )
        audit, info = validate_book(
            m, plan, trial, arm, book, scenario, exit_on=exit_day
        )
        _check_conversions(m, trial, book, prepared[2])
        marks = risk.one_book(m, plan, info, book)
        proofs.update(
            {
                k: audit[k]
                for k in ("days", "orders", "payments", "marks", "max_difference_fen")
            }
        )
        end = book["nav"][-1]
        row = {
            **info,
            "risk": marks,
            "exit_day": exit_day,
            "qualified": bool(info.get("doubled") and marks["within"]),
            "conservative": bool(info.get("doubled") and marks["upper_within"]),
            "cash_goal": bool(
                exit_day
                and end["cash"] >= target
                and not end["market"]
                and marks["within"]
            ),
        }
        if ref is not None and not recent:
            check_reference(row, ref, BASE, scenario, i)
        if not i:
            full_book = book
        rows.append(row)
    return {
        "full": rows[0],
        "trials": rows[1:],
        "audit": {**proofs, "accounts": len(rows)},
    }, full_book
