"""Replay a frozen historical week into an append-only local paper journal. No live orders."""

import argparse
import hashlib
import json
from dataclasses import asdict

import pandas as pd

from backtest import freeze, load_scores
from evaluation import latest
from features import Market
from ingest import ROOT, sha
from ledger import Ledger
from reconcile import checked


def immutable(path, body):
    payload = (
        json.dumps(body, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        checked(path.read_bytes() == payload, f"immutable journal disagrees {path}")
    else:
        with path.open("xb") as fp:
            fp.write(payload)
    return hashlib.sha256(payload).hexdigest()


def replay(signal, strategy, through=None):
    info = latest()
    report = json.loads(info.read_bytes())
    checked(strategy in report["results"], "unknown portfolio")
    m = Market("dev")
    p = m.panel
    checked(signal in p.t and signal < m.last, "outside archived data")
    checked(m.manifest["snapshot"] == report["snapshot"], "different data snapshot")
    scores = load_scores(m)
    week = scores[scores.signal == signal]
    checked(len(week) > 0, "no frozen weekly signal")
    t = p.t[signal]
    today = m.days[t]
    execute = m.days[t + 1]
    next_signal = next((d for d in sorted(set(scores.signal)) if d > signal), m.last)
    checked(
        through is None or (execute <= through <= next_signal and through in p.t),
        "outside this trading week",
    )
    parent = info.parent / strategy / "prefunded"
    receipt = json.loads((parent / "reconciliation.json").read_bytes())

    def table(name):
        file = parent / f"{name}.parquet"
        checked(sha(file) == receipt["files"][name], "ledger changed")
        return pd.read_parquet(file)

    account = Ledger(m.cfg, prefunded=True)
    account.day = today
    nav = table("nav")
    first = nav.date.iloc[0]
    if today >= first:
        row = nav.loc[nav.date == today].iloc[0]
        account.cash = int(row.cash)
        holdings = table("holdings")
        before = holdings[holdings.date == today]
        account.holdings = {r.code: int(r.shares) for r in before.itertuples()}
        events = table("distributions")
        if len(events):
            for ev in events[events.date <= today].itertuples():
                if ev.pay > today:
                    account.pending[ev.pay] += int(ev.gross - ev.reserve)
                if ev.delta and ev.listed > today:
                    account.locked[ev.code].append((ev.listed, int(ev.delta)))
        checked(sum(account.pending.values()) == int(row.receivable), "unsettled amount mismatch")
        equity = int(row.equity)
    else:
        equity = account.cash
    plan, basket, summary = freeze(m, account, week, strategy, equity)
    model = json.loads((m.path / "scores.json").read_bytes())
    fit = next(item for item in model["fits"] if item["signal"] == today)
    checked(
        fit["last_observed_outcome"] <= today and fit["execute"] == execute, "invalid training cutoff"
    )
    packet = dict(
        mode="仅历史模拟，禁止发送至券商",
        cutoff=fit["cutoff"],
        trade_date=execute,
        snapshot=report["snapshot"],
        run_id=report["run_id"],
        model=fit["model_sha256"],
        latest_used_label=fit["last_observed_outcome"],
        strategy=strategy,
        scenario="prefunded",
        cash=account.cash,
        holdings=account.holdings.copy(),
        pending=dict(account.pending),
        summary=summary,
        targets=basket,
        orders=[asdict(o) for o in plan],
        unit="分，股",
    )
    folder = ROOT / "artifacts" / "paper" / report["run_id"][:16] / strategy / signal
    digest = immutable(folder / "signal.json", packet)
    if through:
        saved = table("orders")
        saved = saved[saved.date == execute]
        checked(
            saved.code.tolist() == [o.code for o in plan]
            and saved.requested.tolist() == [o.quantity for o in plan],
            "orders disagree with close-only replay",
        )
        for i in range(t + 1, p.t[through] + 1):
            day = m.days[i]
            account.begin(day, m.actions[day])
            if i == t + 1:
                for order in plan:
                    account.trade(order, p.bars(i, order.code))
            holding = {c: p.close(i, c) for c in account.holdings}
            account.close(holding, m.industry(day))
            ref = nav[nav.date == day].iloc[0]
            checked(
                all(
                    account.nav[-1][k] == int(ref[k])
                    for k in ("equity", "cash", "receivable", "market")
                ),
                "replay does not match previously audited week",
            )
            entry = dict(
                previous_sha256=digest,
                date=day,
                closed=account.nav[-1],
                executions=[r for r in account.orders if r["date"] == day],
                distributions=[r for r in account.flows if r["date"] == day],
                positions=[r for r in account.positions if r["date"] == day],
            )
            digest = immutable(folder / f"{day}.json", entry)
    print(f"historical replay {folder} {digest}")
    return folder, digest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--signal", required=True, help="archived signal date, Shanghai time")
    ap.add_argument("--strategy", default="momentum")
    ap.add_argument("--through", help="optionally settle this week through a session close")
    args = ap.parse_args()
    replay(args.signal, args.strategy, args.through)
