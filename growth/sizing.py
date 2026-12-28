"""Execution sensitivity after observing large all-or-nothing sale rejections.

The registered portfolios always run unmodified. This diagnostic never enters
their goal labels or the comparison set.
"""

from collections import Counter
from dataclasses import replace

from growth.goals import calendar_trials
from growth.trade import measure, prepare, read_account, reconcile, simulate
from ledger import price_limits, tradable_qty
from reconcile import checked


def prior_close_sell(order, price, held):
    """Use only signal information. Never use the fill price to choose a lot."""
    if order.quantity >= 0 or order.reason:
        return order
    checked(-order.quantity <= held and price > 0, "inconsistent sale request")
    _, ceiling = price_limits(order.code, order.date, price, False)
    budget_shares = order.capacity // ceiling
    if -order.quantity <= budget_shares:
        return order
    leg = tradable_qty(order.code, budget_shares, held)
    if not leg:
        return replace(order, reason="cap_below_lot")
    return replace(order, quantity=-leg)


def repeated_sales(book):
    """Maximum run of adjacent scheduled weeks with a same-stock sale rejected for capacity."""
    week = {w["date"]: i for i, w in enumerate(book["schedule"])}
    runs = {}
    count = Counter()
    worst = dict(weeks=0, first=None, last=None, code=None)
    for o in book["orders"]:
        if o["requested"] >= 0 or o["reason"] != "liquidity":
            continue
        name = o["code"]
        i = week[o["date"]]
        prev, first, n = runs.get(name, (-2, None, 0))
        if i != prev + 1:
            first, n = o["date"], 0
        runs[name] = (i, first, n + 1)
        if n + 1 > worst["weeks"]:
            worst = dict(weeks=n + 1, first=first, last=o["date"], code=name)
        count[name] += 1
    return dict(rejected=sum(count.values()), names=len(count), longest=worst)


def alternative(m, z, plan, arm, reference, folder):
    full, _ = calendar_trials(m.days, plan)
    unmodified = read_account(folder, names=["orders", "schedule"])
    changed = []

    def rule(order, price, held):
        result = prior_close_sell(order, price, held)
        if result.quantity != order.quantity:
            checked(order.quantity < result.quantity < 0, "oversized sale")
            changed.append(
                dict(
                    code=order.code,
                    date=order.date,
                    initial=order.quantity,
                    revised=result.quantity,
                    capacity=order.capacity,
                    prior_close=price,
                )
            )
        return result

    book = simulate(m, prepare(m, z, arm), plan, arm, "standard", full, exit_rule=rule)
    proof = reconcile(m, book, "standard")
    result = measure(m, book, plan, full)
    return dict(
        primary=repeated_sales(unmodified),
        sliced=repeated_sales(book),
        changes=changed,
        no_lot=sum(o["reason"] == "cap_below_lot" for o in book["orders"]),
        cagr=result["cagr"],
        drawdown=result["drawdown"],
        annual_change=result["cagr"] - reference["full"]["cagr"],
        dd_change=result["drawdown"] - reference["full"]["drawdown"],
        final_fen=result["end_fen"],
        proof=proof,
    )
