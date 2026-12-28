"""Development-only ETF controls. The previous holdout is excluded even from feature calculation."""

import json
from bisect import bisect_left
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from etf_data import CODE, END, FILE, FOLDER, INDEX, PLAN, SPEC, actions, prices
from evaluation import OUT
from features import CONFIG, weekly_indices
from ingest import RAW, ROOT, sha, write_json
from ledger import fen, rounded
from metrics import annual_stats
from reconcile import checked

LOT = PLAN["lot"]
CONFIGURATION = json.loads(CONFIG.read_bytes())
CAPITAL = CONFIGURATION["capital_cny"] * 100


def turnover(qty, mills):
    """Shares are multiples of 100. 1 fen = 10 mills."""
    checked(qty % LOT == 0 and mills > 0 and LOT == 100, "ETF quotation or lot size")
    return abs(qty) * mills // 10


def fee(amount, multiple):
    checked(multiple in (1, 2) and amount >= 0, "invalid cost scenario")
    if not amount:
        return 0
    cfg = CONFIGURATION
    commission = max(fen(cfg["commission_floor_cny"]), rounded(amount * cfg["commission_bps"], 10000))
    return multiple * (commission + rounded(amount * cfg["slippage_bps"], 10000))


def intent(rule, equity, shares, price, trend, uninvested):
    target = CONFIGURATION["max_weight"]
    checked(rule in ("hold", "timing"), "only two registered controls")
    if rule == "hold" and shares:
        return max(0, uninvested * 10 // price // LOT * LOT)
    if rule == "timing" and not trend:
        target *= PLAN["fraction_below"]
    goal = int(target * equity)
    if (
        rule == "timing"
        and shares
        and abs(goal - turnover(shares, price)) < equity * CONFIGURATION["no_trade_band"]
    ):
        return 0
    return goal * 10 // price // LOT * LOT - shares


def fill(wanted, opening, reference, cash, shares, capacity, scale):
    """Price, funding and room only limit pre-existing quantities. They cannot increase a target."""
    lim = PLAN["limit_percent"]
    lo, hi = rounded(reference * (100 - lim), 100), rounded(reference * (100 + lim), 100)
    checked(lo <= opening <= hi, "check fund price rules")
    qty = wanted
    if not wanted:
        return 0, 0, "no_trade"
    if (wanted > 0 and opening == hi) or (wanted < 0 and opening == lo):
        return 0, 0, "limit"
    if wanted < -shares:
        raise ValueError("short selling")
    if turnover(qty, opening) > capacity:
        return 0, 0, "capacity"
    if wanted > 0:
        qty = min(qty, cash * 10 // opening // LOT * LOT)
        while qty and turnover(qty, opening) + fee(turnover(qty, opening), scale) > cash:
            qty -= LOT
    return (
        qty,
        fee(turnover(qty, opening), scale),
        ("cash" if not qty else "filled" if qty == wanted else "partial"),
    )


def run_account(df, divs, period, rule, scale):
    first, end = PLAN["windows"][period]
    dated = df.loc[:end].copy()
    m = dated.index_close.rolling(PLAN["lookback"]).mean()
    amount = dated.amount.rolling(20).mean()
    days = dated.index.tolist()
    start = bisect_left(days, first)
    weeks = {i + 1 for i in weekly_indices(days)}
    checked(start in weeks and end <= END and start >= PLAN["lookback"], "non-comparable start")
    cash = equity = CAPITAL
    shares = uninvested = 0
    payments = defaultdict(int)
    rows = []
    for t in range(start, len(days)):
        day, signal = days[t], days[t - 1]
        wanted = capacity = 0
        above = bool(dated.at[signal, "index_close"] >= m[signal])
        if t in weeks:
            wanted = intent(rule, equity, shares, int(dated.at[signal, "close"]), above, uninvested)
            capacity = fen(float(amount[signal]) * CONFIGURATION["max_order_adv"])
        earned = 0
        if day in divs:
            mills, pay = divs[day]
            earned = turnover(shares, mills)
            payments[pay] += earned
        px = int(dated.at[day, "open"])
        ref = int(dated.at[day, "preclose"])
        q, cost, reason = fill(wanted, px, ref, cash, shares, capacity, scale)
        net = q * px // 10
        cash -= net + cost
        checked(cash >= 0, "prefunding violated")
        if rule == "hold" and shares:
            uninvested = max(0, uninvested - net - cost)
        shares += q
        paid = payments.pop(day, 0)
        cash += paid
        uninvested += paid
        market = turnover(shares, int(dated.at[day, "close"]))
        pending = sum(payments.values())
        equity = cash + market + pending
        rows.append(
            dict(
                date=day,
                signal=signal if t in weeks else "",
                trend=above,
                wanted=wanted,
                filled=q,
                reason=reason,
                price_mills=px,
                turnover=abs(net),
                fee=cost,
                capacity=capacity,
                earned=earned,
                paid=paid,
                pending=pending,
                cash=cash,
                shares=shares,
                market=market,
                equity=equity,
            )
        )
    return pd.DataFrame(rows)


def verify(rows, df, divs, scale):
    """Independent event replay including declared distributions and payment timing."""
    cash, shares, due = CAPITAL, 0, defaultdict(int)
    dates = df.index.tolist()
    previous = dates.index(rows.date.iloc[0]) - 1
    for r in rows.itertuples():
        i = previous + 1
        checked(
            dates[i] == r.date and int(df.at[r.date, "open"]) == r.price_mills,
            "missing date / bad opening",
        )
        if r.signal:
            checked(
                r.signal == dates[previous]
                and pd.Timestamp(r.signal).isocalendar()[:2] != pd.Timestamp(r.date).isocalendar()[:2],
                "unavailable order",
            )
        else:
            checked(r.wanted == r.filled == 0, "unscheduled trade")
        previous = i
        declared = 0
        if r.date in divs:
            mills, pay = divs[r.date]
            declared = shares * mills // 10
            due[pay] += declared
        value = Decimal(abs(r.filled) * r.price_mills) / 10
        checked(
            r.filled % 100 == 0 and 0 <= value <= r.capacity and value == r.turnover,
            "trade unit or volume",
        )
        checked(0 <= r.filled <= r.wanted or r.wanted <= r.filled <= 0, "resized trade")

        def component(name, v=value):
            return int((v * CONFIGURATION[name] / 10000).to_integral_value(rounding=ROUND_HALF_UP))

        fees = (
            scale
            * (
                max(CONFIGURATION["commission_floor_cny"] * 100, component("commission_bps"))
                + component("slippage_bps")
            )
            if r.filled
            else 0
        )
        checked(fees == r.fee, "fee discrepancy")
        cash -= (1 if r.filled > 0 else -1) * int(value) + fees
        shares += r.filled
        checked(cash >= 0 and shares >= 0, "overdraft")
        payment = due.pop(r.date, 0)
        cash += payment
        market = shares * int(df.at[r.date, "close"]) // 10
        checked(
            (
                declared,
                payment,
                sum(due.values()),
                cash,
                shares,
                market,
                cash + market + sum(due.values()),
            )
            == (r.earned, r.paid, r.pending, r.cash, r.shares, r.market, r.equity),
            "ETF balance mismatch",
        )
    checked(not due, "unpaid dividend")
    return len(rows)


def statistics(rows, buy_hold, df, first, last):
    nav = rows.set_index("date")
    prior = nav.equity.shift(1, fill_value=CAPITAL)
    ret = nav.equity / prior - 1
    ref = buy_hold.set_index("date").equity
    bench = ref / ref.shift(1, fill_value=CAPITAL) - 1
    span = nav.loc[first:last]
    previous = df.index[df.index.get_loc(span.index[0]) - 1]
    out = annual_stats(ret.loc[first:last], bench.loc[first:last], span.index.tolist(), previous)
    return dict(
        **out,
        orders=int((span.wanted != 0).sum()),
        filled=int((span.filled != 0).sum()),
        rejected=span.loc[span.wanted.ne(0) & span.filled.eq(0)].reason.value_counts().to_dict(),
        costs=float(span.fee.sum() / 100),
        cash_paid=float(span.paid.sum() / 100),
        mean_weight=float((span.market / span.equity).mean()),
        final=float(span.equity.iloc[-1] / 100),
    )


def review():
    df = prices()
    divs = actions(df)
    paths = [
        SPEC,
        CONFIG,
        FILE,
        INDEX,
        RAW / "calendar.parquet",
        FOLDER / "protocol.json",
        Path(__file__),
        ROOT / "etf_data.py",
        *[RAW / "actions" / f"{CODE}_{y}.parquet" for y in range(2015, 2025)],
    ]
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    folder = OUT / "etf_dev"
    folder.mkdir(parents=True, exist_ok=True)
    periods = {}
    for period, (a, b) in PLAN["windows"].items():
        periods[period] = {}
        for scale in (1, 2):
            for rule in ("hold", "timing"):
                rows = run_account(df, divs, period, rule, scale)
                path = folder / f"{period}-{rule}-{scale}.parquet"
                rows.to_parquet(path, index=False, compression="zstd")
                saved = pd.read_parquet(path)
                n = verify(saved, df, divs, scale)
                if rule == "hold":
                    passive = saved
                result = statistics(saved, passive, df, a, b)
                stages = {}
                for y in range(int(a[:4]), int(b[:4]) + 1, 2):
                    stages[str(y)] = statistics(saved, passive, df, f"{y}-01-01", f"{y + 1}-12-31")
                periods[period][rule + str(scale)] = dict(
                    overall=result, slices=stages, verified=n, sha256=sha(path)
                )
                print(
                    period,
                    rule,
                    scale,
                    n,
                    "days",
                    f"{result['total']:.2%}",
                    "max drawdown",
                    f"{result['drawdown']:.2%}",
                    result["rejected"],
                    "costs",
                    result["costs"],
                )
    write_json(
        folder / "diagnostic.json",
        dict(phase="development_only", spec=PLAN, inputs=inputs, results=periods),
    )
    return periods


if __name__ == "__main__":
    review()
