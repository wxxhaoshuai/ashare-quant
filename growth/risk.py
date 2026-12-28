"""Risk sensitivity for an open-only, long-only simulation with daily OHLC bars.

The maximum drawdown of opening and closing snapshots is observable within the
model. The high/low envelope is deliberately adverse and need not be attainable:
securities can reach their extremes at different times, even in reverse order.
"""

import numpy as np
import pandas as pd

from reconcile import checked

PHASES = ("起始现金", "开盘成交前", "开盘扣费后", "收盘")


def checkpoints(initial, anchor, dates, net_open, close, envelope_high, envelope_low, fees):
    start = int(initial)
    opening = np.asarray(net_open, dtype=np.int64)
    closing = np.asarray(close, dtype=np.int64)
    hi = np.asarray(envelope_high, dtype=np.int64)
    lo = np.asarray(envelope_low, dtype=np.int64)
    costs = np.asarray(fees, dtype=np.int64)
    checked(
        start > 0
        and 0 < len(dates) == len(opening) == len(closing) == len(hi) == len(lo) == len(costs),
        "incomplete risk path",
    )
    checked(
        (costs >= 0).all()
        and (lo > 0).all()
        and (hi >= opening).all()
        and (hi >= closing).all()
        and (lo <= opening).all()
        and (lo <= closing).all(),
        "impossible risk marks",
    )
    gross = opening + costs
    path = np.r_[start, np.column_stack([gross, opening, closing]).ravel()]
    peaks = np.maximum.accumulate(path)
    drops = peaks - path
    levels = drops / peaks
    k = int(levels.argmax())
    peak = int(path[: k + 1].argmax())

    def stamp(i):
        if i == 0:
            return [anchor, PHASES[0]]
        return [dates[(i - 1) // 3], PHASES[(i - 1) % 3 + 1]]

    # Compare integer money exactly. The threshold is the locked 25% mandate.
    beyond = np.flatnonzero(4 * drops > peaks)
    extreme = np.maximum.accumulate(np.maximum(np.maximum(hi, gross), start))
    upper = (extreme - lo) / extreme
    worst = int(upper.argmax())
    checked(upper[worst] + 1e-12 >= levels[k], "OHLC envelope misses opening exposure")
    return dict(
        drawdown=float(levels[k]),
        peak=stamp(peak),
        trough=stamp(k),
        first_breach=stamp(int(beyond[0])) if len(beyond) else None,
        within=not len(beyond),
        upper=float(upper[worst]),
        upper_date=dates[worst],
        upper_within=bool(np.all(4 * (extreme - lo) <= extreme)),
        high_fen=int(peaks[k]),
        low_fen=int(path[k]),
    )


def audit_frames(panel, plan, rows, nav, holdings, orders):
    """Reconstruct after-open exposure from holdings, raw unadjusted bars and booked fees.

    Within this model no trades happen after the open. Cash plus receivables is unchanged
    by the close-of-day settlement transfer. Before-open wealth adds back opening costs.
    """
    checked(plan["goal"]["max_drawdown"] == 0.25, "new drawdown mandate")
    index = pd.MultiIndex.from_frame(nav[["trial", "date"]])
    checked(index.is_unique and not nav.empty, "ambiguous daily rows")

    def lookup(frame):
        ix = index.get_indexer(pd.MultiIndex.from_frame(frame[["trial", "date"]]))
        checked((ix >= 0).all(), "positions or orders outside ledger")
        return ix

    place = lookup(holdings)
    h = holdings
    t = h.date.map(panel.t).to_numpy()
    j = h.code.map(panel.j).to_numpy()
    qty = h.shares.to_numpy(dtype=np.int64)
    cash = nav.cash.to_numpy(dtype=np.int64) + nav.receivable.to_numpy(dtype=np.int64)

    def marks(raw):
        levels = raw[t, j]
        checked((levels > 0).all(), "missing risk quote")
        v = cash.copy()
        np.add.at(v, place, qty * levels)
        return v

    close = marks(panel.c)
    checked(np.array_equal(close, nav.equity.to_numpy()), "close and cash totals disagree")
    opening, hi, lo = marks(panel.o), marks(panel.h), marks(panel.low)
    fees = np.zeros(len(nav), dtype=np.int64)
    np.add.at(
        fees,
        lookup(orders),
        orders[["commission", "transfer", "stamp", "impact"]].sum(axis=1).to_numpy(dtype=np.int64),
    )
    answer = {}
    positions = nav.groupby("trial", sort=False).indices
    checked(
        len(rows) == len(positions) and set(positions) == {r["key"] for r in rows},
        "risk windows missing",
    )
    for r in rows:
        k = r["key"]
        at = positions[k]
        dates = nav.date.iloc[at].tolist()
        checked(
            dates[0] == r["first"]
            and dates[-1] == r["last"]
            and dates == panel.days[panel.t[r["anchor"]] + 1 : panel.t[r["last"]] + 1],
            "unaligned risk dates",
        )
        info = checkpoints(
            r["start_fen"], r["anchor"], dates, opening[at], close[at], hi[at], lo[at], fees[at]
        )
        checked(
            info["drawdown"] + 1e-12 >= r["drawdown"]
            and (not info["within"] or r["within"])
            and int(fees[at].sum()) == r["cost_fen"],
            "drawdown decreased with additional marks or charges changed",
        )
        answer[k] = info
    return answer


def campaign(m, plan, reference, folder):
    def read(name, fields):
        return pd.read_parquet(folder / f"{name}.parquet", columns=["trial", "date", *fields])

    nav = read("nav", ["cash", "receivable", "equity"])
    holdings = read("holdings", ["code", "shares"])
    orders = read("orders", ["commission", "transfer", "stamp", "impact"])
    return audit_frames(m.panel, plan, [reference["full"], *reference["trials"]], nav, holdings, orders)


def one_book(m, plan, row, book):
    def frame(name, fields):
        result = pd.DataFrame(book[name], columns=["date", *fields])
        result["trial"] = row["key"]
        return result

    return audit_frames(
        m.panel,
        plan,
        [row],
        frame("nav", ["cash", "receivable", "equity"]),
        frame("holdings", ["code", "shares"]),
        frame("orders", ["commission", "transfer", "stamp", "impact"]),
    )[row["key"]]


def compare(m, plan, folder, groups, rows, supplement, exits):
    output = {}
    for bucket, specs in groups.items():
        refs = rows if bucket == "accounts" else supplement["results"]
        for a in specs:
            key = a["id"]
            output[key] = {}
            for s in plan["scenarios"]:
                q = refs[key][s]
                measures = campaign(m, plan, q, folder / bucket / key / s)
                cash = exits[key][s]
                pairs = {r["key"]: r for r in cash["trials"]}
                after = {
                    k: cash["details"][k]["risk"] if k in cash["details"] else measures[k]
                    for k in pairs
                }

                def subset(trials, data):
                    return dict(
                        breaches=sum(not data[r["key"]]["within"] for r in trials),
                        passed_close=sum(r["within"] and not data[r["key"]]["within"] for r in trials),
                        robust_count=sum(data[r["key"]]["upper_within"] for r in trials),
                        hits=[r["key"] for r in trials if r["doubled"] and data[r["key"]]["within"]],
                        envelope_hits=[
                            r["key"] for r in trials if r["doubled"] and data[r["key"]]["upper_within"]
                        ],
                        worst=max(data[r["key"]]["drawdown"] for r in trials),
                    )

                output[key][s] = dict(
                    marks=measures,
                    primary=subset(q["trials"], measures),
                    exit_test=subset(cash["trials"], after),
                )
    return output
