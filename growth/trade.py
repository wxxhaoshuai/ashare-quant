"""Independent cash restarts. Keep the original share-based matcher for every trial."""

from contextlib import ExitStack
from dataclasses import asdict, replace
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from backtest import SCENARIOS, freeze
from growth import HERE, peaks
from growth.cushion import limit
from growth.design import load
from growth.goals import calendar_trials, summary, track
from growth.model import score_times
from ingest import sha, write_json
from ledger import Ledger
from reconcile import checked, verify
from reserved import convert

TABLES = ("nav", "orders", "holdings", "distributions", "targets", "schedule")


def exposure(policy, strong, breadth, vol, equity, peak, cfg, *, goal=None):
    """Only use information known after the signal close. Never reset the high-water mark."""
    checked(
        0 < equity <= peak and 0 <= breadth <= 1 and np.isfinite(vol) and vol >= 0, "invalid risk state"
    )
    weight = cfg["max"]
    if policy == "base":
        return weight if strong else weight / 2
    if policy == "full":
        return weight
    if policy in ("cushion", "peaks"):
        checked(goal is not None, "missing drawdown objective")
        return limit(equity, peak, weight, goal["max_drawdown"])
    checked(policy == "guard", "unknown exposure policy")
    if not strong:
        weight = min(weight, cfg["very_weak"] if breadth < cfg["breadth_floor"] else cfg["weak"])
    if vol:
        weight = min(weight, cfg["target_index_vol"] / vol)
    # Compare monetary values in integer fen to basis-point thresholds.
    for level, cap in [("brake", "brake_cap"), ("deep_brake", "deep_cap")]:
        if (peak - equity) * 10000 >= round(cfg[level] * 10000) * peak:
            weight = min(weight, cfg[cap])
    checked(0 < weight <= 1, "leverage or negative exposure")
    return weight


def prepare(m, z, arm):
    cfg = dict(
        m.cfg,
        positions=arm["n"],
        max_names_per_industry=arm["group"],
        keep_rank=arm["keep"],
        no_trade_band=arm["band"],
    )
    market = SimpleNamespace(cfg=cfg, panel=m.panel, universe=m.universe, days=m.days)
    subset = z[["t", "code", "signal", "execute", "industry", arm["signal"]]].rename(
        columns={arm["signal"]: "buffered"}
    )
    weeks = {}
    for t, rows in subset.groupby("t", sort=False):
        signal, day = m.days[t : t + 2]
        checked(
            rows.code.is_unique
            and rows.signal.eq(signal).all()
            and rows.execute.eq(day).all()
            and len(rows) >= arm["n"],
            "malformed executable week",
        )
        indicators = z.loc[rows.index[0], ["strong", "breadth", "index_vol"]]
        info = (bool(indicators.strong), float(indicators.breadth), float(indicators.index_vol))
        weeks[day] = (rows, info)
    checked(list(weeks) == [m.days[t + 1] for t in score_times(m)], "incomplete weekly decisions")
    changes = {e["effective"]: e for e in load(HERE / "merger.json")}
    return market, weeks, changes


def simulate(m, prepared, plan, arm, scenario, trial, *, exit_rule=None, goal_exit=False):
    context, weeks, changes = prepared
    checked(not goal_exit or (trial.key != "full" and exit_rule is None), "invalid exit diagnostic")
    p = m.panel
    a = Ledger(context.cfg, *SCENARIOS[scenario])
    a.day = trial.anchor
    equity = peak = a.cash
    done = False
    target = a.cash * plan["goal"]["multiple"]
    targets, schedule = [], []
    for t in range(p.t[trial.first], p.t[trial.last] + 1):
        day = m.days[t]
        orders = []
        if day in weeks:
            rows, indicators = weeks[day]
            # The prior weekly close is the latest observation available before this open.
            done = done or (goal_exit and equity >= target)
            context.cfg["max_weight"] = (
                0.0
                if done
                else exposure(
                    arm["risk"], *indicators, equity, peak, plan["exposure"], goal=plan["goal"]
                )
            )
            orders, basket, decision = freeze(context, a, rows, "buffered", equity)
            checked(decision["signal"] == a.day and decision["date"] == day, "nonconsecutive signal")
            if exit_rule is not None:
                orders = [
                    exit_rule(order, p.close(t - 1, order.code), a.holdings.get(order.code, 0))
                    if order.quantity < 0
                    else order
                    for order in orders
                ]
            decision.update(
                strategy=arm["id"],
                prior_peak=peak,
                strong=indicators[0],
                breadth=indicators[1],
                index_vol=indicators[2],
            )
            targets.extend(basket)
            schedule.append(decision)
        a.begin(day, m.actions.get(day, ()))
        merger = changes.get(day)
        if merger:
            convert(a, merger)
        # This mark is recorded after today's orders have been frozen. The first
        # possible change is at the next rebalance, never at today's execution.
        if arm["risk"] == "peaks":
            peak = max(peak, peaks.before_trading(a, p, t))
        for order in orders:
            if merger and order.code == merger["old"]:
                order = replace(order, reason="converted")
            a.trade(order, p.bars(t, order.code))
        equity = a.close({c: p.close(t, c) for c in a.holdings}, m.industry(day))
        peak = max(equity, peak)
    return dict(
        nav=a.nav,
        orders=a.orders,
        holdings=a.positions,
        distributions=a.flows,
        targets=targets,
        schedule=schedule,
    )


def reconcile(m, book, scenario):
    p = m.panel
    return verify(
        book["nav"],
        book["orders"],
        book["distributions"],
        book["holdings"],
        m.cfg,
        SCENARIOS[scenario][0],
        price_check=lambda d, c: p.close(p.t[d], c),
        opening_check=lambda d, c: int(p.o[p.t[d], p.j[c]]),
    )


def measure(m, book, plan, trial):
    nav, orders, schedule = book["nav"], book["orders"], book["schedule"]
    dates = [trial.anchor, *(r["date"] for r in nav)]
    checked(dates == m.days[m.panel.t[trial.anchor] : m.panel.t[trial.last] + 1], "ledger date gaps")
    eq = np.array([plan["capital_cny"] * 100, *(r["equity"] for r in nav)], dtype=np.int64)
    out = track(dates, eq, plan["goal"], full=trial.key == "full")
    ret = np.diff(eq) / eq[:-1]
    idx = m.index["H00300"].loc[trial.anchor : trial.last].to_numpy()
    exc = ret - np.diff(idx) / idx[:-1]

    def annual(x):
        return float(x.mean() / x.std(ddof=1) * sqrt(244)) if x.std(ddof=1) > 1e-12 else None

    fees = {c: sum(r[c] for r in orders) for c in ("commission", "stamp", "transfer", "impact")}
    traded = sum(abs(r["filled"]) * r["price"] for r in orders)
    out.update(
        days=len(nav),
        weeks=len(schedule),
        orders=len(orders),
        fills=sum(bool(r["filled"]) for r in orders),
        cost_fen=sum(fees.values()),
        costs=fees,
        turnover=float(traded / (2 * eq[:-1].mean())),
        sharpe=annual(ret),
        information=annual(exc),
        average_weight=float(np.mean([r["market"] / r["equity"] for r in nav])),
        max_stock=max(r["max_name"] for r in nav),
        max_industry=max(r["max_sector"] for r in nav),
        mean_positions=float(np.mean([r["positions"] for r in nav])),
        n_limited=sum(r["exposure"] < plan["exposure"]["max"] for r in schedule),
        n_full_baskets=sum(r["target_count"] for r in schedule) / len(schedule),
        gross_dividends=sum(r["gross"] for r in book["distributions"]),
        dividend_reserve=sum(r["reserve"] for r in book["distributions"]),
    )
    return {**asdict(trial), **out}


def write_campaign(m, plan, z, arm, scenario, dest):
    """One parquet row group per ledger, compressed without losing order or monetary precision."""
    dest.mkdir(parents=True, exist_ok=True)
    prepared = prepare(m, z, arm)
    full, trials = calendar_trials(m.days, plan)
    writers, rows, checks = {}, [], {}
    with ExitStack() as stack:
        for trial in [full, *trials]:
            book = simulate(m, prepared, plan, arm, scenario, trial)
            audit = reconcile(m, book, scenario)
            rows.append(measure(m, book, plan, trial))
            mapping = {}
            for name, table in book.items():
                if not table:
                    continue
                data = pa.Table.from_pylist(table)
                data = data.append_column("trial", pa.array([trial.key] * len(table)))
                if name not in writers:
                    writer = pq.ParquetWriter(dest / f"{name}.parquet", data.schema, compression="zstd")
                    writers[name] = (stack.enter_context(writer), 0)
                writer, idx = writers[name]
                writer.write_table(data, row_group_size=len(table))
                mapping[name] = idx
                writers[name] = (writer, idx + 1)
            checks[trial.key] = dict(groups=mapping, **audit)
    main = rows.pop(0)
    files = {k: sha(dest / f"{k}.parquet") for k in writers}
    result = dict(
        strategy=arm["id"], scenario=scenario, full=main, trials=rows, summary=summary(rows, main)
    )
    write_json(dest / "audit.json", dict(files=files, accounts=checks))
    write_json(dest / "outcomes.json", result)
    return result


def read_account(folder, key="full", names=TABLES):
    audit = load(folder / "audit.json")
    groups = audit["accounts"][key]["groups"]
    book = {}
    for n in names:
        if n in groups:
            with pq.ParquetFile(folder / f"{n}.parquet") as f:
                frame = f.read_row_group(groups[n])
            checked(frame.column("trial").to_pylist() == [key] * len(frame), "wrong ledger group")
            book[n] = frame.drop(["trial"]).to_pylist()
        else:
            book[n] = []
    return book
