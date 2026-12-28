"""Cash-restarted historical accounts with a prior-close score and exposure cap.

Reuse the frozen matcher and the phase-eight ledger layout. Independently rebuild
targets from the old holdings, and opening peaks from the new holdings plus fees.
No model fitting, live service or write access to the original account archive.
"""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pandas.api.types import is_float_dtype, is_integer_dtype

from alpha import OLD, PLAN, ROOT
from alpha.accounts import CAPITAL, META, _attribute, _files, _ledgers, _windows
from alpha.common import encode, guard, read, sha, write
from backtest import SCENARIOS, freeze
from features import Market
from flow import archive
from flow.accounts import BASE, FIELDS, _calendar, _check_conversions, _prepare
from growth import peaks, risk
from growth.cushion import limit
from growth.design import design
from growth.goals import benchmark_row
from growth.inputs import market
from growth.trade import TABLES, measure, reconcile
from ledger import Ledger, fen, price_limits, tradable_qty
from reconcile import by_day, independent_fees
from reserved import convert

CONTROLS = ("price", "combined")
MAX_WEIGHT = 0.98
TARGET = CAPITAL * 2


def _panel(rows, arms, reference):
    guard(
        rows.columns.is_unique and set(CONTROLS) <= set(arms), "列名重复或缺少固定对照"
    )
    for k, name in arms.items():
        guard(
            isinstance(k, str)
            and re.fullmatch("[a-z][a-z0-9_]{0,63}", k)
            and not re.search(
                r"gain|label|future|outcome|target|return|fwd|forward|^y$|^ret|_cap$", k
            )
            and k not in [*META, "buffered"]
            and isinstance(name, str)
            and name.strip(),
            f"无效策略名或含未来标签 {k}",
        )
    caps = [k + "_cap" for k in arms]
    fields = [*META, *arms, *caps]
    guard(set(fields) <= set(rows), "策略评分或仓位上限缺失")
    z = rows[fields].reset_index(drop=True).copy()
    keys = [*META, *CONTROLS]
    ref = reference.loc[reference["sample"].isin(archive.SAMPLES), keys].reset_index(
        drop=True
    )
    guard(
        len(z) == len(ref) > 0
        and all(np.array_equal(z[k].to_numpy(), ref[k].to_numpy()) for k in keys),
        "六期对照评分、名单、行业、顺序或时钟变化",
    )
    for k in [*arms, *caps]:
        guard(
            (is_float_dtype(z[k]) or is_integer_dtype(z[k]))
            and np.isfinite(z[k].to_numpy(dtype=float, na_value=np.nan)).all(),
            f"{k} 存在非数值或非有限评分、仓位",
        )
        if is_integer_dtype(z[k]):
            guard(z[k].between(-(2**53), 2**53).all(), "整数评分超出精确范围")
        z[k] = z[k].astype(float)
    guard(
        z[caps].ge(0).all().all()
        and z[caps].le(MAX_WEIGHT).all().all()
        and z.groupby("execute", sort=False)[caps].nunique().eq(1).all().all()
        and all(z[k + "_cap"].eq(MAX_WEIGHT).all() for k in CONTROLS),
        "仓位越界、同周仓位不一致或固定对照仓位变化",
    )
    return z


@dataclass(frozen=True)
class _Inputs:
    context: object
    weeks: dict
    changes: dict
    caps: dict
    ranks: dict
    arm: dict


def _prepare_arm(m, z, k, plan, times, recent):
    base = next(a for a in peaks.arms(plan) if a["id"] == BASE)
    arm = {**base, "id": f"peaks_{k}", "signal": k}
    guard(
        (arm["risk"], arm["n"], arm["group"], arm["keep"], arm["band"])
        == ("peaks", 20, 4, 60, 0.01),
        "原价量组合规则变化",
    )
    context, weeks, changes = _prepare(m, z[[*FIELDS, k]], k, plan, arm, times, recent)
    caps = z.drop_duplicates("execute").set_index("execute")[k + "_cap"].to_dict()
    guard(list(caps) == list(weeks), "仓位日期不全")
    # Independent score ordering, including the ascending security-id tiebreak.
    ranks = {}
    for day, (frame, _) in weeks.items():
        ranked = sorted(zip(-frame.buffered, frame.code, frame.industry, strict=True))
        ranks[day] = [(c, sector) for _, c, sector in ranked]
    return _Inputs(context, weeks, changes, caps, ranks, arm)


def _simulate(m, data, plan, scenario, trial):
    p = m.panel
    a = Ledger(data.context.cfg, *SCENARIOS[scenario])
    a.day = trial.anchor
    equity = peak = a.cash
    exiting = False
    targets, schedule = [], []
    for t in range(p.t[trial.first], p.t[trial.last] + 1):
        day = m.days[t]
        orders = []
        if day in data.weeks:
            rows, indicators = data.weeks[day]
            exiting = exiting or (trial.key != "full" and equity >= TARGET)
            cap = data.caps[day]
            budget = limit(
                equity, peak, plan["exposure"]["max"], plan["goal"]["max_drawdown"]
            )
            data.context.cfg["max_weight"] = 0.0 if exiting else min(budget, cap)
            orders, basket, decision = freeze(data.context, a, rows, "buffered", equity)
            guard(decision["signal"] == a.day and decision["date"] == day, "周信号错位")
            decision.update(
                strategy=data.arm["id"],
                prior_peak=peak,
                strong=indicators[0],
                breadth=indicators[1],
                index_vol=indicators[2],
                cap=cap,
                budget=budget,
                exiting=exiting,
            )
            targets.extend(basket)
            schedule.append(decision)
        # Only here may the opening tick, conversion and ex-date events enter.
        a.begin(day, m.actions.get(day, ()))
        merger = data.changes.get(day)
        if merger:
            convert(a, merger)
        peak = max(peak, peaks.before_trading(a, p, t))
        for order in orders:
            if merger and order.code == merger["old"]:
                order = replace(order, reason="converted")
            a.trade(order, p.bars(t, order.code))
        equity = a.close({c: p.close(t, c) for c in a.holdings}, m.industry(day))
        peak = max(equity, peak)
    return {
        "nav": a.nav,
        "orders": a.orders,
        "holdings": a.positions,
        "distributions": a.flows,
        "targets": targets,
        "schedule": schedule,
    }


def _picks(ranks, held):
    retained = [(c, s) for c, s in ranks[:60] if c in held]
    seen = {c for c, _ in retained}
    selected, sectors = [], Counter()
    for c, s in chain(retained, ((c, s) for c, s in ranks if c not in seen)):
        if s and sectors[s] < 4:
            sectors[s] += 1
            selected.append(c)
            if len(selected) == 20:
                break
    guard(len(selected) == 20, "可用行业或候选不足")
    return selected


def _requests(p, t, ranks, held, equity, weight, targets):
    picks = _picks(ranks, held)
    unit = int(equity * weight / 20)
    selected, requests = [], []
    for c in [*sorted(held.keys() - set(picks)), *picks]:
        px = p.close(t - 1, c)
        old = held.get(c, 0)
        wanted = unit if c in picks else 0
        band = old > 0 and wanted > 0 and abs(wanted - old * px) < equity * 0.01
        delta = 0 if band else wanted // px - old
        q = tradable_qty(c, delta) if delta >= 0 else -tradable_qty(c, -delta, old)
        if q:
            requests.append((c, q))
        if c in picks:
            selected.append(
                {
                    "signal": p.days[t - 1],
                    "date": p.days[t],
                    "code": c,
                    "rank": len(selected) + 1,
                    "price": px,
                    "target_value": wanted,
                    "existing": old,
                    "requested": q,
                    "band": band,
                    "below_lot": not old and not q,
                }
            )
    guard(selected == targets, "仓位上限、持仓缓冲、目标名单或股数不符")
    return sorted(requests, key=lambda item: item[1] > 0)


def _distributions(m, day, held, flows):
    expected = {}
    for e in m.actions.get(day, ()):
        shares = held.get(e.code, 0)
        if not shares:
            continue
        gross = e.cash * shares * 100
        reserve = (
            (e.cash + e.gift) * shares * 100 * Decimal(str(m.cfg["dividend_reserve"]))
        )
        expected[e.code] = (
            shares,
            int((e.gift + e.split) * shares),
            int(gross.to_integral_value(rounding=ROUND_HALF_UP)),
            int(reserve.to_integral_value(rounding=ROUND_HALF_UP)),
            e.listed,
            e.pay if e.cash else day,
        )
    actual = {
        f["code"]: (
            f["shares"],
            f["delta"],
            f["gross"],
            f["reserve"],
            f["listed"],
            f["pay"],
        )
        for f in flows
        if f["kind"] == "distribution"
    }
    guard(
        actual == expected
        and len(actual) == sum(f["kind"] == "distribution" for f in flows),
        "分派漏记、重复或股数金额有误",
    )


def _match(p, t, c, q, available, shares, cap, ceiling, converted, refused):
    """Reconstruct even rejected orders from the opening tick and pre-open constraints."""
    if converted:
        return 0, "converted"
    if refused:
        return 0, "cash_reserve"
    j = p.j[c]
    if not p.open_active[t, j]:
        return 0, "suspended"
    px = int(p.o[t, j])
    st = bool(p.st[t, j])
    lo, hi = price_limits(c, p.days[t], int(p.prev[t, j]), st)
    if not lo <= px <= hi:
        return px, "special_price_rule"
    if q > 0:
        if st:
            return px, "risk_warning"
        if px == hi:
            return px, "limit_up"
        if ceiling and px > ceiling:
            return px, "buy_limit"
    else:
        if px == lo:
            return px, "limit_down"
        if -q > available.get(c, 0):
            return px, "unavailable_shares"
    if tradable_qty(c, abs(q), shares.get(c) if q < 0 else None) != abs(q):
        return px, "invalid_lot"
    if abs(q) * px > cap:
        return px, "liquidity"
    return px, "filled"


def _fills(m, t, scenario, cash, orders, available, shares, merger):
    p = m.panel
    d = p.days[t]
    scale, prefunded = SCENARIOS[scenario]
    reserve = budget = cash
    fees = 0
    for r in orders:
        c, q = r["code"], r["requested"]
        cap = fen(float(p.adv[t - 1, p.j[c]]) * m.cfg["max_order_adv"])
        ceiling = 0
        refused = False
        if prefunded and q > 0:
            ceiling = price_limits(c, d, p.close(t - 1, c), False)[1]
            charge = sum(independent_fees(d, q, ceiling, m.cfg, scale).values())
            locked = q * ceiling + charge
            refused = locked > reserve
            if not refused:
                reserve -= locked
        guard(
            (r["signal"], r["capacity"], r["ceiling"]) == (p.days[t - 1], cap, ceiling),
            "订单使用非前收数据、成交额或限价错误",
        )
        converted = merger and merger["old"] == c
        px, reason = _match(
            p, t, c, q, available, shares, cap, ceiling, converted, refused
        )
        if reason == "filled":
            # Filled fees have already been independently recomputed in reconcile().
            charge = (
                sum(r[k] for k in ("commission", "stamp", "transfer", "impact"))
                if r["filled"]
                else sum(independent_fees(d, q, px, m.cfg, scale).values())
            )
            amount = q * px + charge
            if cash < amount or (q > 0 and prefunded and budget < amount):
                reason = "cash"
            else:
                cash -= amount
                fees += charge
                if q > 0:
                    budget -= amount
        guard(
            (r["price"], r["reason"], r["cash"]) == (px, reason, cash),
            "成交、拒单原因或预留现金不符",
        )
    return fees


def _audit(m, data, scenario, trial, book):
    proof = reconcile(m, book, scenario)
    _check_conversions(m, trial, book, data.changes)
    schedule = {w["date"]: w for w in book["schedule"]}
    guard(
        len(book["schedule"]) == len(schedule)
        and list(schedule) == [d for d in data.weeks if trial.first <= d <= trial.last],
        "周信号遗漏或重复",
    )
    holdings, flows, orders, targets = (
        by_day(book[k]) for k in ("holdings", "distributions", "orders", "targets")
    )
    guard(set(orders) <= set(schedule) == set(targets), "订单或目标日期不符")
    peak = cash = prior = CAPITAL
    exit_day = None
    p = m.panel
    held, locks = {}, []
    for row in book["nav"]:
        day = row["date"]
        t = p.t[day]
        w = schedule.get(day)
        if w is not None:
            if trial.key != "full" and prior >= TARGET and not exit_day:
                exit_day = day
            # Independent integer formulation of the prior 25% high-water floor.
            budget = min(MAX_WEIGHT, max(0, 4 * prior - 3 * peak) / prior)
            weight = 0.0 if exit_day else min(budget, data.caps[day])
            guard(
                w["signal"] == p.days[t - 1]
                and w["strategy"] == data.arm["id"]
                and (w["prior_equity"], w["prior_peak"]) == (prior, peak)
                and w["budget"] == budget
                and w["cap"] == data.caps[day]
                and w["exiting"] == bool(exit_day)
                and w["exposure"] == weight
                and w["planned_orders"] == len(orders[day])
                and w["target_count"] == len(targets[day]) == 20,
                "账户高点、开盘前权益、退出状态或仓位约束异常",
            )
            requests = _requests(
                p, t, data.ranks[day], held, prior, weight, targets[day]
            )
            guard(
                requests == [(o["code"], o["requested"]) for o in orders[day]],
                "调仓顺序或委托股数不符",
            )
        _distributions(m, day, held, flows[day])
        available = held.copy()
        for f in flows[day]:
            c = f["code"]
            available[c] = available.get(c, 0) + f["delta"]
            if f["delta"] > 0 and f["listed"] > day:
                locks.append((c, f["listed"], f["delta"]))
        locks = [lock for lock in locks if lock[1] > day]
        shares = available.copy() if locks else available
        for c, _, qty in locks:
            available[c] -= qty
        fees = _fills(
            m, t, scenario, cash, orders[day], available, shares, data.changes.get(day)
        )
        for o in orders[day]:
            if o["filled"] < 0:
                available[o["code"]] += o["filled"]
        held = {h["code"]: h["shares"] for h in holdings[day]}
        guard(
            all(h["sellable"] == available.get(h["code"], 0) for h in holdings[day]),
            "T+1 或送转股锁定错误",
        )
        # At the open, executed stock and cash legs cancel. Add back only fees.
        cash = row["cash"]
        opening = (
            cash
            + row["receivable"]
            + fees
            + sum(n * int(p.o[t, p.j[c]]) for c, n in held.items())
        )
        prior = row["equity"]
        peak = max(peak, opening, prior)
    return proof, exit_day


def _run(m, data, plan, scenario, trial):
    book = _simulate(m, data, plan, scenario, trial)
    proof, exit_day = _audit(m, data, scenario, trial, book)
    info = measure(m, book, plan, trial)
    marks = risk.one_book(m, plan, info, book)
    guard(
        info["start_fen"] == CAPITAL
        and proof["max_difference_fen"] == 0
        and proof["final_equity_fen"] == info["end_fen"],
        "期初现金或期末对账结果有误",
    )
    end = book["nav"][-1]
    row = dict(
        **info,
        risk=marks,
        exit_day=exit_day,
        qualified=bool(info.get("doubled") and marks["within"]),
        conservative=bool(info.get("doubled") and marks["upper_within"]),
        cash_goal=bool(
            exit_day and end["cash"] >= TARGET and not end["market"] and marks["within"]
        ),
    )
    return row, book, proof


def _control(sample, k, mode, trial, row, book, refs, audit):
    guard(
        row == refs[trial.key], f"六期固定对照摘要不符 {sample}/{k}/{mode}/{trial.key}"
    )
    audit["matched_controls"] += 1
    if trial.key == "full":
        # Phase six preserved line items only for the continuous account.
        source = OLD / "ledgers" / sample / k / mode
        for table in TABLES:
            saved = pq.read_table(source / f"{table}.parquet")
            current = pa.Table.from_pylist(book[table])
            if table == "schedule":
                current = current.drop(["cap", "budget", "exiting"])
            guard(
                saved.equals(current),
                f"六期连续账户明细不符 {sample}/{k}/{mode}/{table}",
            )
            audit["matched_tables"] += 1


def _segment(m, plan, z, arms, sample, dest, replay, result, baseline):
    recent = sample == "recent"
    full, trials, times = _calendar(m, plan, recent)
    guard(
        m.cfg["capital_cny"] == plan["capital_cny"] == 1_000_000
        and (len(times), len(trials)) == ((100, 0) if recent else (408, 73)),
        "初始资金、信号周或窗口数量变化",
    )
    quotes = m.index.loc[full.anchor : full.last, "H00300"]
    curves = result["nav"][sample] = {
        "dates": quotes.index.tolist(),
        "bench": np.rint(CAPITAL * quotes.to_numpy() / quotes.iloc[0])
        .astype(np.int64)
        .tolist(),
        "arms": {},
    }
    audit = result["audit"]
    benchmarks = {t.key: benchmark_row(m, t, plan)["total"] for t in [full, *trials]}
    price = {}
    for k in [*CONTROLS, *sorted(set(arms) - set(CONTROLS))]:
        data = _prepare_arm(m, z, k, plan, times, recent)
        paths = curves["arms"][k] = {}
        for mode in archive.SCENARIOS:
            folder = dest / sample / k / mode if dest else None
            if k in CONTROLS:
                original = baseline[k][mode]
                refs = {r["key"]: r for r in [original["full"], *original["trials"]]}
                guard(set(refs) == {t.key for t in [full, *trials]}, "六期对照窗口缺失")
            windows = []
            with _ledgers(folder, replay) as record:
                for trial in [full, *trials]:
                    row, book, proof = _run(m, data, plan, mode, trial)
                    record(trial.key, book, proof)
                    audit.update(
                        {f: proof[f] for f in ("days", "orders", "payments", "marks")}
                    )
                    audit["accounts"] += 1
                    audit["fills"] += row["fills"]
                    audit["weeks"] += row["weeks"]
                    if k in CONTROLS:
                        _control(sample, k, mode, trial, row, book, refs, audit)
                    if k == "price":
                        price[mode, trial.key] = row["total"]
                    marks = row["risk"]
                    bench = benchmarks[trial.key]
                    row.update(
                        sample=sample,
                        arm=k,
                        name=arms[k],
                        scenario=mode,
                        net_fen=row["end_fen"] - CAPITAL,
                        open_dd=marks["drawdown"],
                        open_within=marks["within"],
                        upper=marks["upper"],
                        upper_within=marks["upper_within"],
                        bench=bench,
                        vs_price=row["total"] - price[mode, trial.key],
                        vs_bench=row["total"] - bench,
                    )
                    if trial.key == "full":
                        primary = row
                        primary["pnl"] = _attribute(row, book, mode)
                        paths[mode] = [CAPITAL, *(r["equity"] for r in book["nav"])]
                    else:
                        windows.append(row)
            primary.update(_windows(windows))
            result["accounts"].append(primary)
            result["windows"].extend(windows)


def _sources():
    frozen = sha(OLD / "completed.json")
    guard(
        frozen == read(PLAN)["upstream"]["artifacts/flow/completed.json"],
        "六期回测档案发生变化",
    )
    files = (
        "alpha/accounts.py",
        "alpha/common.py",
        "alpha/plan.json",
        "growth/cushion.py",
        "growth/peaks.py",
        "growth/plan.json",
        "flow/pnl.py",
        "flow/archive.py",
        "artifacts/flow/scores.parquet",
        *archive.FIT_FILES,
    )
    return {
        "engine": sha(__file__),
        "protocol": sha(ROOT / "adapt/plan.json"),
        "frozen": frozen,
        "scores": sha(OLD / "scores.parquet"),
        "flow": archive.book_inputs(OLD),
        "sources": archive.fingerprints([ROOT / f for f in files]),
    }


def _evaluate(rows, arms, dest, replay):
    plan = design()
    source = _sources()
    reference, baseline = archive.review()
    z = _panel(rows, arms, reference)
    del reference
    inputs = {
        **source,
        "arms": dict(arms),
        "rows": len(z),
        "weeks": z.t.nunique(),
        "signals": {
            k: hashlib.sha256(z[k].to_numpy(dtype="<f8").tobytes()).hexdigest()
            for arm in arms
            for k in (arm, arm + "_cap")
        },
        "goal": plan["goal"],
        "windows": "2017 至 2024 年按月重启 73 个两年窗口，允许重叠。翻倍按期末权益与开收盘回撤判定。连续账户不止盈，近期另以现金重启且不足两年。",
        "benchmark": "沪深 300 全收益，同期累计收益之差。",
    }
    result = {
        "inputs": inputs,
        "accounts": [],
        "windows": [],
        "nav": {},
        "audit": Counter(max_difference_fen=0),
    }
    if replay:
        guard(read(dest / "summary.json")["inputs"] == inputs, "账户输入变化")
    for sample, loader in (("dev", market), ("recent", lambda: Market("all"))):
        data = z.loc[z["sample"] == sample].reset_index(drop=True)
        _segment(
            loader(), plan, data, arms, sample, dest, replay, result, baseline[sample]
        )
    audit = result["audit"]
    guard(
        audit["matched_controls"] == 450
        and audit["matched_tables"] == 72
        and audit["accounts"] == 225 * len(arms)
        and len(result["windows"]) == 219 * len(arms),
        "固定对照核对、总账户数或两年窗口不全",
    )
    guard(source == _sources(), "运行期间账本代码或源文件变化")
    result = json.loads(encode(result))
    if replay:
        guard(read(dest / "summary.json") == result, "账户摘要重放不符")
    elif dest:
        write(dest / "summary.json", result, sealed=True)
        write(dest / "receipt.json", {"files": _files(dest)}, sealed=True)
    return result


def evaluate(rows, arms, *, output=None):
    """Use memory or a fresh directory. Existing sealed accounts are only verified."""
    if output is None:
        return _evaluate(rows, arms, None, False)
    folder = Path(output)
    if folder.exists() and any(folder.iterdir()):
        return verify(rows, arms, output=folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".adapt-books-") as stage:
        books = Path(stage) / "books"
        result = _evaluate(rows, arms, books, False)
        books.rename(folder)
    return result


def verify(rows, arms, *, output):
    """Read-only exact replay of all daily marks, positions, orders and summaries."""
    folder = Path(output)
    guard((folder / "receipt.json").is_file(), "账户未封存")
    guard(
        read(folder / "receipt.json") == {"files": _files(folder)}, "账户增删或指纹变化"
    )
    return _evaluate(rows, arms, folder, True)
