"""One frozen hand case. Quantities are fixtures, not a trading recommendation."""

import json

import pandas as pd

from corporate import normalize
from ingest import DATA, RAW, ROOT, write_json
from ledger import Bar, Ledger, Order, fen
from reconcile import checked, verify
from universe import Universe, calendar


def run():
    cfg = json.loads((ROOT / "experiment.json").read_bytes())
    signal = "2021-06-11"
    days = [d for d in calendar() if signal < d <= "2021-06-18"]
    checked(days == ["2021-06-15", "2021-06-16", "2021-06-17", "2021-06-18"], "wrong sessions")
    u = Universe()
    old = set(u.members(signal, signal))
    new = set(u.members(days[0], signal))
    checked(
        len(new - old) == len(old - new) == 25
        and "sh.600004" in old - new
        and "sh.600079" in new - old
        and "sh.600031" in old & new,
        "incorrect switch",
    )
    scenario = {"sh.600004": -1000, "sh.600031": 1000, "sh.600079": 1000}
    panel = {}
    plan = json.loads((DATA / "dev_bars.json").read_bytes())
    for c in scenario:
        path = next(RAW / "bars" / f"{t}_{a}_{b}.parquet" for t, a, b in plan if t == c)
        if c == "sh.600079" and not path.exists():
            path = RAW / "bars" / "sh.600079_2021-05-01_2021-06-18.parquet"
        panel[c] = pd.read_parquet(path).set_index("date")
    dist = normalize(pd.read_parquet(RAW / "actions" / "sh.600031_2021.parquet").to_dict("records"))
    acct = Ledger(cfg, prefunded=True)
    initial = {"cash": 8831000, "shares": {"sh.600004": 1000}}
    acct.cash = initial["cash"]
    acct.holdings = initial["shares"].copy()
    acct.day = signal
    checked(fen(panel["sh.600004"].at[signal, "close"]) == 1169, "wrong starting mark")
    orders = []
    for c, q in scenario.items():
        trailing = panel[c].loc[:signal, "amount"].tail(20).astype(float)
        checked(len(trailing) == 20, "insufficient turnover history")
        orders.append(Order(signal, days[0], c, q, fen(trailing.mean() * cfg["max_order_adv"])))
    for dt in days:
        acct.begin(dt, [ev for ev in dist if ev.ex == dt])
        if dt == days[0]:
            for order in orders:
                row = panel[order.code].loc[dt]
                acct.trade(
                    order,
                    Bar(fen(row.open), fen(row.preclose), row.tradestatus == "1", row.isST == "1"),
                )
            checked(acct.sellable("sh.600031") == 0, "newly purchased shares resold")
        acct.close({c: fen(panel[c].at[dt, "close"]) for c in acct.holdings})
    audit = verify(
        acct.nav,
        acct.orders,
        acct.flows,
        acct.positions,
        cfg,
        opening=initial,
        price_check=lambda d, c: fen(panel[c].at[d, "close"]),
        opening_check=lambda d, c: fen(panel[c].at[d, "open"]),
    )
    # External arithmetic in fen, independent from the functions that charge and settle orders.
    checked([r["price"] for r in acct.orders] == [1168, 2826, 2675], "unexpected opening prices")
    checked([r["cash"] for r in acct.orders] == [9996725, 7168407, 4491212], "cash failed")
    checked([(r["gross"], r["reserve"]) for r in acct.flows] == [(60000, 12000)], "dividend failed")
    checked(
        acct.nav[-1]["equity"] == 10003212 and acct.cash == 4539212, "final NAV differs from hand case"
    )
    info = dict(
        scenario="2021年端午节后调仓手算，固定数量用于测试。金额单位为分，不是策略收益。",
        signal=signal + "T20:00:00+08:00",
        opening=initial,
        opening_equity=10000000,
        orders=acct.orders,
        distributions=acct.flows,
        nav=acct.nav,
        positions=acct.positions,
        reconciliation=audit,
    )
    write_json(ROOT / "reports" / "week-2021-06-11.json", info)
    print(audit)
    return info


if __name__ == "__main__":
    run()
