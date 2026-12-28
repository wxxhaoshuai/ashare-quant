"""A share paper ledger. All monetary balances are integer fen; all shares are integers."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal


def rounded(n, d):
    """Non-negative n/d rounded to the nearest integer, ties up."""
    if n < 0 or d <= 0:
        raise ValueError("expected non-negative value and positive denominator")
    return (2 * n + d) // (2 * d)


def fen(yuan):
    return int((Decimal(str(yuan)) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def lot_size(code):
    return (200, 1) if code.startswith(("sh.688", "sh.689")) else (100, 100)


def tradable_qty(code, wanted, full_position=None):
    minimum, increment = lot_size(code)
    if wanted <= 0:
        return 0
    if wanted == full_position:
        return wanted
    return (wanted // increment) * increment if wanted >= minimum else 0


def price_limits(code, day, preclose, st):
    if preclose <= 0:
        raise ValueError("invalid exchange reference")
    if code.startswith(("sh.688", "sh.689")) or (code.startswith("sz.30") and day >= "2020-08-24"):
        pct = 20
    else:
        pct = 5 if st and day < "2026-07-06" else 10
    lower, upper = rounded(preclose * (100 - pct), 100), rounded(preclose * (100 + pct), 100)
    return min(lower, preclose - 1), max(upper, preclose + 1)


@dataclass(frozen=True)
class Costs:
    commission: int = 0
    stamp: int = 0
    transfer: int = 0
    impact: int = 0

    @property
    def total(self):
        return self.commission + self.stamp + self.transfer + self.impact


def charges(day, turnover, sale, cfg, scale=1):
    if day < "2015-08-01" or scale not in (1, 2) or turnover <= 0:
        raise ValueError("unsupported trading date, cost scale or amount")
    commission = max(fen(cfg["commission_floor_cny"]), rounded(turnover * cfg["commission_bps"], 10000))
    stamp = rounded(turnover * (5 if day >= "2023-08-28" else 10), 10000) if sale else 0
    transfer = rounded(turnover * (1 if day >= "2022-04-29" else 2), 100000)
    impact = rounded(turnover * cfg["slippage_bps"], 10000)
    return Costs(*(x * scale for x in [commission, stamp, transfer, impact]))


@dataclass(frozen=True)
class Bar:
    opening: int
    previous: int
    active: bool
    st: bool


@dataclass(frozen=True)
class Action:
    code: str
    register: str
    ex: str
    pay: str
    listed: str
    cash: Decimal  # yuan per share before tax
    gift: Decimal  # stock dividend per share
    split: Decimal  # capital reserve conversion per share


@dataclass(frozen=True)
class Order:
    signal: str
    date: str
    code: str
    quantity: int  # positive buy, negative sell
    capacity: int  # fen based on trailing turnover known at signal
    reason: str = ""
    ceiling: int = 0


class Ledger:
    def __init__(self, cfg, scale=1, prefunded=False):
        self.cfg = cfg
        self.scale = scale
        self.prefunded = prefunded
        self.cash = fen(cfg["capital_cny"])
        self.holdings = {}
        self.locked = defaultdict(list)
        self.pending = defaultdict(int)
        self.orders = []
        self.flows = []
        self.nav = []
        self.positions = []
        self.day = ""
        self.closed = True
        self.seen = set()
        self.blocked = set()

    def sellable(self, code):
        return self.holdings.get(code, 0) - sum(q for _, q in self.locked.get(code, ()))

    def begin(self, day, actions=()):
        if not self.closed or day <= self.day:
            raise ValueError("non-increasing or incomplete trading day")
        prior = self.day
        self.day, self.closed = day, False
        self.seen.clear()
        self.blocked.clear()
        for code in list(self.locked):
            self.locked[code] = [(t, q) for t, q in self.locked[code] if t and t > day]
            if not self.locked[code]:
                del self.locked[code]
        processed = set()
        for event in actions:
            c = event.code
            if c in processed or event.ex != day:
                raise ValueError(f"duplicate or misplaced ex event {day} {c}")
            processed.add(c)
            shares = self.holdings.get(c, 0)
            if not shares:
                continue
            if event.register != prior or min(event.cash, event.gift, event.split) < 0:
                raise ValueError(f"unverified entitlement {day} {c}")
            if event.cash and event.pay < day or (event.gift + event.split) and event.listed < day:
                raise ValueError(f"invalid settlement dates {day} {c}")
            gross = fen(event.cash * shares)
            bonus = int((event.gift + event.split) * shares)
            # Conservative reserve. No later release modeled. Par value for stock gifts assumed 1 yuan.
            reserve = fen(
                (event.cash + event.gift) * shares * Decimal(str(self.cfg["dividend_reserve"]))
            )
            if bonus:
                self.holdings[c] += bonus
                if event.listed > day:
                    self.locked[c].append((event.listed, bonus))
            due = event.pay if event.cash else day
            self.pending[due] += gross - reserve
            self.flows.append(
                dict(
                    date=day,
                    code=c,
                    kind="distribution",
                    shares=shares,
                    delta=bonus,
                    gross=gross,
                    reserve=reserve,
                    pay=due,
                    listed=event.listed,
                )
            )
        self.budget = self.cash

    def trade(self, order, bar):
        c, q = order.code, order.quantity
        buy = q > 0
        if self.closed or order.date != self.day or order.signal >= self.day or not q or c in self.seen:
            raise ValueError("invalid, same-day or duplicate order")
        self.seen.add(c)
        reason = order.reason
        price = 0
        if not reason:
            if bar is None:
                raise ValueError(f"missing opening record {c} {self.day}")
            if not bar.active or (c in self.blocked):
                reason = "suspended"
            elif bar.opening <= 0:
                raise ValueError(f"invalid execution price {c} {self.day}")
            else:
                price = bar.opening
                lo, hi = price_limits(c, self.day, bar.previous, bar.st)
                if not lo <= price <= hi:
                    reason = "special_price_rule"
                elif buy and bar.st:
                    reason = "risk_warning"
                elif buy and price >= hi:
                    reason = "limit_up"
                elif buy and order.ceiling and price > order.ceiling:
                    reason = "buy_limit"
                elif not buy and price <= lo:
                    reason = "limit_down"
                elif not buy and self.sellable(c) < -q:
                    reason = "unavailable_shares"
                elif tradable_qty(c, abs(q), None if buy else self.holdings.get(c)) != abs(q):
                    reason = "invalid_lot"
                elif abs(q) * price > order.capacity:
                    reason = "liquidity"
        if not reason:
            value = abs(q) * price
            fee = charges(self.day, value, not buy, self.cfg, self.scale)
            if buy and value + fee.total > (self.budget if self.prefunded else self.cash):
                reason = "cash"
            elif self.cash - q * price - fee.total < 0:
                reason = "cash"
        if reason:
            fee = Costs()
            fill = 0
        else:
            self.cash -= q * price + fee.total
            if buy:
                self.budget -= q * price + fee.total
                # Purchases become available at the start of the next trading session.
                self.locked[c].append(("", q))
            self.holdings[c] = self.holdings.get(c, 0) + q
            if not self.holdings[c]:
                del self.holdings[c]
            fill = q
        row = dict(
            signal=order.signal,
            date=self.day,
            code=c,
            requested=q,
            filled=fill,
            price=price,
            capacity=order.capacity,
            ceiling=order.ceiling,
            reason=reason or "filled",
            cash=self.cash,
            **asdict(fee),
        )
        self.orders.append(row)
        return row

    def close(self, prices, industries=None):
        if self.closed:
            raise ValueError("no open session")
        self.cash += self.pending.pop(self.day, 0)
        if self.cash < 0 or any(k < self.day for k in self.pending):
            raise ValueError(f"negative cash or unsettled payment {self.day}")
        market = 0
        by_industry = defaultdict(int)
        largest = 0
        for c, q in self.holdings.items():
            p = prices.get(c)
            if p is None or p <= 0 or q <= 0 or not 0 <= self.sellable(c) <= q:
                raise ValueError(f"invalid position {self.day} {c} {p} {q}")
            value = q * p
            market += value
            sector = (industries or {}).get(c, "unknown")
            largest = max(largest, value)
            by_industry[sector] += value
            self.positions.append(
                dict(
                    date=self.day,
                    code=c,
                    shares=q,
                    sellable=self.sellable(c),
                    price=p,
                    value=value,
                    industry=sector,
                )
            )
        pending = sum(self.pending.values())
        equity = self.cash + market + pending
        if equity <= 0:
            raise ValueError("insolvent ledger")
        self.nav.append(
            dict(
                date=self.day,
                cash=self.cash,
                receivable=pending,
                market=market,
                equity=equity,
                positions=len(self.holdings),
                max_name=largest / equity,
                max_sector=max(by_industry.values(), default=0) / equity,
            )
        )
        self.closed = True
        return equity
