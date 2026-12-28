"""Second accounting pass over exported events, without using the matcher's balances."""

from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def independent_fees(day, quantity, price, cfg, multiple):
    def charge(numerator, denominator):
        return int(
            (Decimal(value) * Decimal(str(numerator)) / denominator).to_integral_value(
                rounding=ROUND_HALF_UP
            )
        )

    value = abs(quantity) * price
    return dict(
        commission=multiple
        * max(int(cfg["commission_floor_cny"] * 100), charge(cfg["commission_bps"], 10000)),
        impact=multiple * charge(cfg["slippage_bps"], 10000),
        transfer=multiple * charge(2 if day < "2022-04-29" else 1, 100000),
        stamp=multiple * (charge(10 if day < "2023-08-28" else 5, 10000) if quantity < 0 else 0),
    )


def by_day(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["date"]].append(row)
    return groups


def verify(
    nav, orders, flows, positions, cfg, multiple=1, opening=None, price_check=None, opening_check=None
):
    """Recompute holdings, totals and daily cash identity. Optional raw-price cross-check."""
    opening = opening or {}
    cash = opening.get("cash", int(cfg["capital_cny"] * 100))
    qty = defaultdict(int, opening.get("shares", {}))
    payables = defaultdict(int)
    transactions, distributions, book = map(by_day, [orders, flows, positions])
    last = ""
    for day in nav:
        dt = day["date"]
        checked(dt > last, "duplicate or reversed NAV date")
        last = dt
        for f in distributions.pop(dt, []):
            checked(qty[f["code"]] == f["shares"], f"wrong entitlement {dt} {f['code']}")
            qty[f["code"]] += f["delta"]
            payables[f["pay"]] += f["gross"] - f["reserve"]
        for r in transactions.pop(dt, []):
            c, n = r["code"], r["filled"]
            checked(r["signal"] < dt, f"same-day signal {dt}")
            if n:
                checked(
                    r["reason"] == "filled" and n == r["requested"] and r["price"] > 0, "invalid fill"
                )
                expected = independent_fees(dt, n, r["price"], cfg, multiple)
                checked(all(r[k] == v for k, v in expected.items()), f"fees disagree {dt} {c}")
                if opening_check:
                    checked(r["price"] == opening_check(dt, c), f"raw open mismatch {dt} {c}")
                cash -= n * r["price"] + sum(expected.values())
                qty[c] += n
                checked(qty[c] >= 0 and cash >= 0, "negative cash or short position")
            else:
                checked(
                    r["reason"] != "filled"
                    and not any(r[k] for k in ["commission", "impact", "transfer", "stamp"]),
                    "rejected order charged",
                )
            checked(cash == r["cash"], f"order cash mismatch {dt}")
        cash += payables.pop(dt, 0)
        marks = book.pop(dt, [])
        checked(len(marks) == len({r["code"] for r in marks}), "duplicate mark")
        checked(
            {r["code"]: r["shares"] for r in marks} == {k: v for k, v in qty.items() if v},
            f"holding mismatch {dt}",
        )
        market = 0
        for r in marks:
            c = r["code"]
            px = price_check(dt, c) if price_check else r["price"]
            checked(
                px == r["price"] and r["value"] == qty[c] * px and px > 0,
                f"raw close mismatch {dt} {c}",
            )
            market += qty[c] * px
        receivable = sum(payables.values())
        checked(
            (cash, market, receivable, cash + market + receivable)
            == (day["cash"], day["market"], day["receivable"], day["equity"]),
            f"balance mismatch {dt}",
        )
    checked(nav and not (transactions or distributions or book), "missing NAV day")
    return dict(
        days=len(nav),
        orders=len(orders),
        payments=len(flows),
        marks=len(positions),
        final_equity_fen=nav[-1]["equity"],
        max_difference_fen=0,
    )
