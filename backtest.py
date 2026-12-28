"""Generate frozen share quantities from a close, then match against a distinct open."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from ingest import ROOT, sha, write_json
from ledger import Ledger, Order, charges, fen, price_limits, tradable_qty
from reconcile import checked, verify

SCENARIOS = {"standard": (1, False), "double": (2, False), "prefunded": (1, True)}


def select(scores, strategy, positions, cfg):
    if strategy == "equal":
        return sorted(scores.code.tolist())
    ranked = scores.sort_values([strategy, "code"], ascending=[False, True], kind="stable")
    names = ranked.code.tolist()
    groups = dict(zip(ranked.code, ranked.industry, strict=True))
    if strategy in ("buffered", "defensive"):
        keep = [c for c in names[: cfg["keep_rank"]] if positions.get(c, 0) > 0]
        names = keep + [c for c in names if c not in keep]
    result = []
    count = Counter()
    for code in names:
        sector = groups[code]
        if not sector or count[sector] >= cfg["max_names_per_industry"]:
            continue
        result.append(code)
        count[sector] += 1
        if len(result) >= cfg["positions"]:
            break
    return result


def freeze(m, account, scores, strategy, equity):
    """Does not read any opening price, status or future outcome of the execution day."""
    p = m.panel
    cfg = m.cfg
    t = int(scores.t.iloc[0])
    signal, day = m.days[t : t + 2]
    checked((scores.signal == signal).all() and (scores.execute == day).all(), "inconsistent timing")
    expected = m.universe.members(day, signal)
    checked(set(scores.code) == set(p.codes[p.eligible(t, expected, cfg)]), "incomplete cross-section")
    picks = select(scores, strategy, account.holdings, cfg)
    n = len(picks) if strategy == "equal" else cfg["positions"]
    exposure = cfg["max_weight"] * (0.5 if strategy == "defensive" and not m.trend[signal] else 1.0)
    target = int(equity * exposure / n)
    orders = []
    targets = []
    prefunding = account.cash
    # Sell first in deterministic order, then buy in score order. No hindsight resizing.
    outsiders = sorted(set(account.holdings) - set(picks))
    for c in outsiders + picks:
        held = account.holdings.get(c, 0)
        px = p.close(t, c)
        checked(px > 0, f"missing signal mark {c} {signal}")
        desired = target if c in picks else 0
        band = (
            strategy in ("buffered", "defensive")
            and held > 0
            and desired > 0
            and abs(desired - held * px) < equity * cfg["no_trade_band"]
        )
        quantity = 0
        diff = desired // px - held
        if not band:
            if diff > 0:
                quantity = tradable_qty(c, diff)
            elif diff < 0:
                quantity = -tradable_qty(c, -diff, held)
        if c in picks:
            targets.append(
                dict(
                    signal=signal,
                    date=day,
                    code=c,
                    rank=len(targets) + 1,
                    price=px,
                    target_value=desired,
                    existing=held,
                    requested=quantity,
                    band=band,
                    below_lot=not held and not quantity,
                )
            )
        if quantity:
            capacity = fen(float(p.adv[t, p.j[c]]) * cfg["max_order_adv"])
            reason = ""
            ceiling = 0
            if account.prefunded and quantity > 0:
                # Lock each order at the board limit known from the signal close.
                # Neither proceeds nor releases from opening rejections can finance other buys.
                _, ceiling = price_limits(c, day, px, False)
                reserve = ceiling * quantity
                reserve += charges(day, reserve, False, cfg, account.scale).total
                if reserve > prefunding:
                    reason = "cash_reserve"
                else:
                    prefunding -= reserve
            orders.append(Order(signal, day, c, quantity, capacity, reason, ceiling))
    orders.sort(key=lambda order: order.quantity > 0)
    summary = dict(
        signal=signal,
        date=day,
        strategy=strategy,
        eligible=len(scores),
        target_count=len(picks),
        below_lot=sum(row["below_lot"] for row in targets),
        exposure=exposure,
        planned_orders=len(orders),
        prior_equity=equity,
    )
    return orders, targets, summary


def load_scores(m):
    meta = json.loads((m.path / "scores.json").read_bytes())
    checked(
        meta["key"] == m.key
        and meta["sha256"] == sha(m.path / "scores.parquet")
        and meta["code_hash"] == sha(ROOT / "signals.py"),
        "changed model inputs",
    )
    for fit in meta["fits"]:
        checked(
            fit["last_observed_outcome"] <= fit["signal"] < fit["execute"], "invalid model timeline"
        )
    z = pd.read_parquet(m.path / "scores.parquet")
    checked(not z.duplicated(["signal", "code"]).any(), "duplicate weekly stocks")
    return z


def simulate(m, scores, strategy, scenario, folder, start=None, end=None):
    scale, prefunded = SCENARIOS[scenario]
    account = Ledger(m.cfg, scale, prefunded)
    p = m.panel
    start = start or m.cfg["validation"][0]
    end = end or m.last
    first = next(i for i, d in enumerate(m.days) if d >= start)
    last = p.t[end]
    account.day = m.days[first - 1]
    weeks = {k: g for k, g in scores.groupby("execute") if m.days[first] <= k <= end}
    targets = []
    schedules = []
    expected = {
        m.days[i]
        for i in range(first, last + 1)
        if pd.Timestamp(m.days[i - 1]).isocalendar()[:2] != pd.Timestamp(m.days[i]).isocalendar()[:2]
    }
    checked(set(weeks) == expected, f"missing or extra signals {sorted(expected ^ set(weeks))[:4]}")
    equity = account.cash
    for t in range(first, last + 1):
        day = m.days[t]
        orders = []
        if day in weeks:
            orders, basket, summary = freeze(m, account, weeks[day], strategy, equity)
            targets.extend(basket)
            schedules.append(summary)
        account.begin(day, m.actions[day])
        for o in orders:
            account.trade(o, p.bars(t, o.code))
        prices = {c: p.close(t, c) for c in account.holdings}
        equity = account.close(prices, m.industry(day))
    check = verify(
        account.nav,
        account.orders,
        account.flows,
        account.positions,
        m.cfg,
        scale,
        price_check=lambda day, c: p.close(p.t[day], c),
        opening_check=lambda day, c: int(p.o[p.t[day], p.j[c]]),
    )
    folder = Path(folder) / strategy / scenario
    folder.mkdir(parents=True, exist_ok=True)
    tables = dict(
        nav=account.nav,
        orders=account.orders,
        distributions=account.flows,
        holdings=account.positions,
        targets=targets,
        schedule=schedules,
    )
    files = {}
    for name, items in tables.items():
        path = folder / f"{name}.parquet"
        pd.DataFrame(items).to_parquet(path, index=False, compression="zstd")
        files[name] = sha(path)
    write_json(
        folder / "reconciliation.json",
        dict(
            **check, files=files, snapshot=m.manifest["snapshot"], strategy=strategy, scenario=scenario
        ),
    )
    return folder


def audit_files(m, directory):
    """Reread all ledgers from disk and reconstruct positions, cash, prices and fees."""
    path = Path(directory)
    report = json.loads((path / "reconciliation.json").read_bytes())
    rows = {}
    for k, digest in report["files"].items():
        f = path / f"{k}.parquet"
        checked(sha(f) == digest, f"change in {f}")
        if k in ("nav", "orders", "distributions", "holdings"):
            rows[k] = pd.read_parquet(f).to_dict("records")
    p = m.panel
    return verify(
        rows["nav"],
        rows["orders"],
        rows["distributions"],
        rows["holdings"],
        m.cfg,
        SCENARIOS[report["scenario"]][0],
        price_check=lambda d, c: p.close(p.t[d], c),
        opening_check=lambda d, c: int(p.o[p.t[d], p.j[c]]),
    )
