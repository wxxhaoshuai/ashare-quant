"""Offline SuperMind paper Trade bridge. Custom UTF-8 CSV, not platform-tested.

The caller supplies one simulation's de-identified fills and attests its scope.
The tag cannot authenticate the source. No platform functions or account access.
last_price already includes costs. Keep the reported costs separate for display.
"""

import csv
import io
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Context, Decimal, localcontext

from alpha import safeguard
from alpha.common import guard
from p0.fill_clock import Split, timestamp

HEADER = (
    "session,arm,simulation_only,order_book_id,trading_datetime,exec_id,"
    "last_quantity,side,last_price,commission,tax,transaction_cost"
)
SIDES = {"SIDE.BUY": "buy", "SIDE.SELL": "sell"}
AMOUNT = re.compile(r"[0-9]{1,12}(?:\.[0-9]{1,24})?")
TOLERANCE = Decimal("0.000000001")
# Allow 36 significant digits of price, 12 of quantity and ample summation room.
MATH = Context(prec=72)


def _display(amount):
    raw = format(amount, "f")
    return raw.rstrip("0").rstrip(".") if "." in raw else raw


@dataclass
class Totals:
    qty: int = 0
    fills: int = 0
    _weighted: Decimal = Decimal(0)
    _cost: Decimal = Decimal(0)
    timing: Split = field(default_factory=Split)

    @property
    def average_yuan(self):
        if not self.qty:
            return "—"
        with localcontext(MATH):
            return _display((self._weighted / self.qty).quantize(Decimal("1e-24")))

    @property
    def reported_cost_yuan(self):
        return _display(self._cost)


def read_csv(stream, arm, *, cutoff=None):
    """Read per-fill increments for one sealed session and one strategy."""
    guard(arm in safeguard.COUNTS, "未知方案")
    rows = csv.reader(stream, strict=True)
    columns = HEADER.split(",")
    guard(next(rows, None) == columns, "请按 SuperMind 模拟成交模板的表头与列序整理")
    seen = set()
    totals = defaultdict(Totals)
    for row in rows:
        line = f"CSV 第 {rows.line_num} 行 · "
        guard(len(row) == len(columns), line + "列数错误")
        day, group, paper, symbol, stamp, ident, qty, side, *amounts = row
        guard(day == safeguard.SESSION and group == arm, line + "交易日或方案不符")
        guard(paper == "true", line + "仅接受明确标记为模拟的记录")
        time = timestamp(stamp, line, cutoff)
        guard(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", ident),
            line + "成交号无效",
        )
        guard(ident not in seen, line + "重复成交号")
        seen.add(ident)
        guard(
            re.fullmatch(r"(?:6[0-9]{5}\.SH|[03][0-9]{5}\.SZ)", symbol)
            and side in SIDES,
            line + "证券代码或方向无效",
        )
        guard(re.fullmatch(r"[0-9]{1,12}", qty), line + "股数须为正整数")
        quantity = int(qty)
        guard(quantity > 0, line + "股数须为正整数")
        guard(all(AMOUNT.fullmatch(a) for a in amounts), line + "金额须为非负十进制元")
        price, commission, tax, cost = map(Decimal, amounts)
        guard(price > 0, line + "含成本单价须大于零")
        with localcontext(MATH):
            guard(
                abs(commission + tax - cost) <= TOLERANCE,
                line + "手续费与税费之和不符",
            )
            code = f"{symbol[-2:].lower()}.{symbol[:6]}"
            total = totals[code, SIDES[side]]
            total.qty += quantity
            total.timing.add(time, quantity)
            total.fills += 1
            total._weighted += price * quantity
            total._cost += cost
    guard(seen, "没有模拟成交，不能凭空表推定零成交")
    return dict(totals)


def _amount_text(value):
    """Expand small numeric values without permitting exponent syntax in CSV."""
    if isinstance(value, (Decimal, float)):
        amount = Decimal(str(value))
        guard(
            amount.is_finite()
            and -24 <= amount.as_tuple().exponent
            and amount.adjusted() < 12,
            "金额精度或范围错误",
        )
        return format(amount, "f")
    return value


def export_trades(trades, arm, *, simulation_only):
    """Serialize local Trade-like objects. Caller must explicitly attest True."""
    guard(simulation_only is True, "仅允许模拟成交")
    guard(arm in safeguard.COUNTS, "未知方案")
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(HEADER.split(","))
    for i, trade in enumerate(trades, 1):
        guard(
            getattr(trade, "session", safeguard.SESSION) == safeguard.SESSION
            and getattr(trade, "arm", arm) == arm
            and getattr(trade, "simulation_only", True) is True,
            f"第 {i} 笔模拟标记、交易日或方案不符",
        )
        try:
            stamp = trade.trading_datetime
            side = trade.side
            ident = trade.exec_id
            guard(type(ident) in (str, int), f"第 {i} 笔成交号无效")
            writer.writerow(
                [
                    safeguard.SESSION,
                    arm,
                    "true",
                    trade.order_book_id,
                    stamp.isoformat() if isinstance(stamp, datetime) else stamp,
                    ident,
                    trade.last_quantity,
                    f"SIDE.{side.name}" if hasattr(side, "name") else side,
                    _amount_text(trade.last_price),
                    _amount_text(trade.commission),
                    _amount_text(trade.tax),
                    _amount_text(trade.transaction_cost),
                ]
            )
        except AttributeError:
            raise ValueError(f"第 {i} 笔缺少模拟成交字段") from None
    out.seek(0)
    read_csv(out, arm)
    return out.getvalue()
