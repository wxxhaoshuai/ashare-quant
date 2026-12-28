"""One-shot continuation for the single defensive rule selected in the frozen experiment.

No other candidate is scored. Reuse the original ranking inputs, selection, fee,
order matching and independent audit functions. Conversion entitlements are the
only additional accounting event in this specific later data window.
"""

import argparse
import hashlib
import json
import platform
import tempfile
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import SCENARIOS, audit_files, freeze, load_scores
from evaluation import LOCK, OUT, check_lock, choose, latest, logic, windows
from features import Market, blocks, forward_label, weekly_indices
from ingest import ROOT, SHANGHAI, sha, write_json
from ledger import Ledger
from metrics import account_metrics, benchmark_metrics
from reconcile import checked, verify


def selected_scores(m, first):
    p = m.panel
    dates = []
    ids = []
    for t in weekly_indices(m.days):
        if m.days[t + 1] < first:
            continue
        names = m.universe.members(m.days[t + 1], m.days[t])
        chosen = p.eligible(t, names, m.cfg)
        checked(len(chosen) >= m.cfg["positions"], "incomplete basket")
        dates.extend([t] * len(chosen))
        ids.extend(chosen)
    times = np.array(dates, dtype=np.int32)
    js = np.array(ids, dtype=np.int32)
    rows = pd.concat(
        [
            blocks(p, times[i : i + 4096], js[i : i + 4096])[["t", "j", "volatility", "medium"]]
            for i in range(0, len(times), 4096)
        ],
        ignore_index=True,
    )
    rows["code"] = p.codes[js]
    rows["signal"] = np.asarray(m.days)[times]
    rows["execute"] = np.asarray(m.days)[times + 1]
    rows["industry"] = [m.industry(d).get(c, "") for d, c in zip(rows.signal, rows.code, strict=True)]
    grouped = rows.groupby("t", sort=False)
    rows["defensive"] = 0.60 * grouped.volatility.rank(
        ascending=False, pct=True
    ) + 0.40 * grouped.medium.rank(pct=True)
    return rows


def verify_equivalence():
    """Before opening the reserve, reproduce every selected development score."""
    lock = check_lock()
    checked(lock["winner"] == "defensive", "this adapter handles only the frozen defensive candidate")
    m = Market()
    reference = load_scores(m)
    again = selected_scores(m, m.cfg["validation"][0])
    for k in ["code", "t", "signal", "execute", "industry", "defensive"]:
        checked(np.array_equal(again[k].values, reference[k].values), f"rule drift in {k}")
    logs = 0
    with tempfile.TemporaryDirectory() as tmp:
        for strategy in ("defensive", "equal"):
            for condition in SCENARIOS:
                other = simulate_with_conversions(
                    m,
                    again,
                    strategy,
                    condition,
                    Path(tmp),
                    m.cfg["validation"][0],
                    m.cfg["development_test"][1],
                )
                original = latest().parent / strategy / condition
                for name in ["orders", "nav", "holdings", "distributions", "targets", "schedule"]:
                    pd.testing.assert_frame_equal(
                        pd.read_parquet(original / f"{name}.parquet"),
                        pd.read_parquet(other / f"{name}.parquet"),
                        check_exact=True,
                    )
                    logs += 1
    proof = dict(
        weeks=again.signal.nunique(),
        observations=len(again),
        same_scores=True,
        identical_tables=logs,
        sha256=sha(Path(__file__)),
        lock=sha(LOCK),
    )
    write_json(OUT / "equivalence.json", proof)
    print("Prior-score reproduction", proof)
    return proof


def convert(account, spec):
    """Convert at the terminated listing date. Shares remain unsellable until listing."""
    old, new = spec["old"], spec["new"]
    dt = account.day
    checked(dt == spec["effective"] and dt <= spec["tradeable"], "wrong conversion date")
    qty = account.holdings.get(old, 0)
    if not qty:
        return
    checked(account.sellable(old) == qty, "pending lots in a merger")
    received = int(Decimal(spec["ratio"]) * qty)
    prior = account.holdings.get(new, 0)
    account.holdings.pop(old)
    if received:
        account.holdings[new] = prior + received
        if dt < spec["tradeable"]:
            account.locked[new].append((spec["tradeable"], received))
    for code, before, delta, kind in [
        (old, qty, -qty, "conversion_out"),
        (new, prior, received, "conversion_in"),
    ]:
        account.flows.append(
            dict(
                date=dt,
                code=code,
                kind=kind,
                shares=before,
                delta=delta,
                gross=0,
                reserve=0,
                pay=dt,
                listed=spec["tradeable"],
            )
        )


def simulate_with_conversions(m, z, strategy, condition, folder, first, last):
    scale, strict = SCENARIOS[condition]
    a = Ledger(m.cfg, scale, strict)
    p = m.panel
    begin = next(i for i, d in enumerate(m.days) if d >= first)
    a.day = m.days[begin - 1]
    equity = a.cash
    by_day = {d: g for d, g in z.groupby("execute")}
    expected = {m.days[t + 1] for t in weekly_indices(m.days) if first <= m.days[t + 1] <= last}
    checked(set(by_day) == expected, "weekly score missing")
    changes = {e["effective"]: e for e in json.loads((ROOT / "conversions.json").read_bytes())}
    targets = []
    schedule = []
    for i in range(begin, p.t[last] + 1):
        d = m.days[i]
        orders = []
        if d in by_day:
            orders, selected, info = freeze(m, a, by_day[d], strategy, equity)
            targets.extend(selected)
            schedule.append(info)
        a.begin(d, m.actions[d])
        if d in changes:
            convert(a, changes[d])
        for order in orders:
            if d in changes and order.code == changes[d]["old"]:
                order = replace(order, reason="converted")
            a.trade(order, p.bars(i, order.code))
        equity = a.close({c: p.close(i, c) for c in a.holdings}, m.industry(d))
    balances = verify(
        a.nav,
        a.orders,
        a.flows,
        a.positions,
        m.cfg,
        scale,
        price_check=lambda day, c: p.close(p.t[day], c),
        opening_check=lambda day, c: int(p.o[p.t[day], p.j[c]]),
    )
    out = folder / strategy / condition
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, items in dict(
        nav=a.nav,
        orders=a.orders,
        distributions=a.flows,
        holdings=a.positions,
        targets=targets,
        schedule=schedule,
    ).items():
        dest = out / f"{name}.parquet"
        pd.DataFrame(items).to_parquet(dest, index=False, compression="zstd")
        files[name] = sha(dest)
    write_json(
        out / "reconciliation.json",
        dict(
            **balances,
            files=files,
            snapshot=m.manifest["snapshot"],
            strategy=strategy,
            scenario=condition,
        ),
    )
    return out


def run():
    lock = check_lock()
    if (OUT / "reserved-completed.json").exists():
        record = json.loads((OUT / "reserved-completed.json").read_bytes())
        checked(sha(latest(True)) == record["sha256"], "reserved results modified")
        print("Reserved evaluation already completed", latest(True))
        return latest(True)
    proof = verify_equivalence()
    m = Market("all")
    cfg = m.cfg
    periods, begin, end = windows(cfg, True)
    key = hashlib.sha256(
        (m.key + sha(LOCK) + proof["sha256"] + sha(ROOT / "reserved_data.py")).encode()
    ).hexdigest()
    marker = OUT / "reserved-started.json"
    if marker.exists():
        checked(
            json.loads(marker.read_bytes())["fingerprint"] == key, "different reserve already submitted"
        )
    else:
        write_json(
            marker,
            dict(
                fingerprint=key,
                candidate=lock["winner"],
                lock=sha(LOCK),
                snapshot=m.manifest["snapshot"],
                time=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            ),
        )
    folder = OUT / f"reserved-{key[:16]}"
    folder.mkdir(exist_ok=True)
    z = selected_scores(m, begin)
    z.to_parquet(m.path / "scores.parquet", index=False)
    score_hash = sha(m.path / "scores.parquet")
    fits = [
        dict(
            signal=d,
            execute=g.execute.iloc[0],
            cutoff=d + "T" + cfg["cutoff"],
            eligible=len(g),
            model="frozen_defensive_rule",
        )
        for d, g in z.groupby("signal")
    ]
    write_json(m.path / "scores.json", dict(key=m.key, fits=fits, sha256=score_hash))
    write_json(
        m.path / "features.json",
        dict(key=m.key, width=2, columns=["volatility", "medium"], rows=len(z)),
    )
    paths = {}
    for name in ("equal", lock["winner"]):
        for scenario in SCENARIOS:
            paths[name, scenario] = simulate_with_conversions(m, z, name, scenario, folder, begin, end)
    # Compute outcome diagnostics only after orders and holdings have been frozen.
    ic_rows = []
    for day, g in z.groupby("execute"):
        t = int(g.t.iloc[0])
        if t + 6 >= len(m.days):
            continue
        y = forward_label(m.panel.adj_open, m.panel.open_active, g.t.values, g.j.values)
        sample = pd.DataFrame({"score": g.defensive.values, "label": y}).dropna()
        ic_rows.append(
            dict(
                date=day,
                mature=m.days[t + 6],
                obs=len(sample),
                defensive=sample["score"].rank().corr(sample.label.rank()),
            )
        )
    ic = pd.DataFrame(ic_rows)
    ic.to_parquet(folder / "rank_ic.parquet", index=False)
    benchmarks = benchmark_metrics(m.index, periods, cfg["benchmark"])
    results = {}
    checks = {}
    for (name, scenario), path in paths.items():
        checks[name + "/" + scenario] = audit_files(m, path)
        results.setdefault(name, {})[scenario] = account_metrics(path, cfg, m.index, periods, ic)
    failed, winner = choose(results, cfg, ["reserved"])
    write_json(folder / "audit.json", checks)
    dest = folder / "evaluation.json"
    write_json(
        dest,
        dict(
            phase="reserved",
            snapshot=m.manifest["snapshot"],
            logic=logic(),
            extension_sha=proof["sha256"],
            data_adapter_sha=sha(ROOT / "reserved_data.py"),
            lock_sha=sha(LOCK),
            run_id=key,
            clock=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            python=platform.python_version(),
            versions={k: version(k) for k in ["numpy", "pandas", "duckdb", "pyarrow"]},
            benchmark=benchmarks,
            periods=periods,
            results=results,
            failures=failed,
            candidate=winner,
            config=cfg,
            score_sha256=score_hash,
        ),
    )
    write_json(OUT / "reserved-latest.json", dict(file=str(dest.relative_to(ROOT)), sha256=sha(dest)))
    write_json(OUT / "reserved-completed.json", dict(run=key, sha256=sha(dest)))
    print(dest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--equivalence", action="store_true")
    if p.parse_args().equivalence:
        verify_equivalence()
    else:
        run()
