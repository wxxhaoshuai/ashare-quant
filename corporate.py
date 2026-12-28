"""Normalize dividend events from the vendor's operating-year endpoint."""

from collections import defaultdict
from datetime import date
from decimal import Decimal

from ledger import Action


def apply_corrections(records, rules, days, observed):
    """Override a specified cash field only. Preserve payment dates, gifts and conversions."""
    from bisect import bisect_left

    grouped = defaultdict(list)
    for r in records:
        grouped[(r["code"], r["dividOperateDate"])].append(dict(r))
    rights = set()
    used = set()
    for rule in rules:
        key = rule["code"], rule["date"]
        if key not in observed:
            continue
        if key in used or not rule["source"].startswith("https://"):
            raise ValueError(f"duplicate or undocumented correction {key}")
        used.add(key)
        if rule["cash"] == "rights":
            if key in grouped:
                raise ValueError(f"rights conflict {key}")
            rights.add(key)
            continue
        code, ex = key
        if not grouped[key]:
            # Supplemental cash-only events verified from the implementation notices.
            grouped[key].append(
                dict(
                    code=code,
                    dividOperateDate=ex,
                    dividPayDate=rule.get("paid", ex),
                    dividRegistDate=days[bisect_left(days, ex) - 1],
                    dividStockMarketDate="",
                    dividStocksPs="",
                    dividReserveToStockPs="",
                    dividCashStock=rule["reason"],
                )
            )
        for row in grouped[key]:
            row["dividCashPsBeforeTax"] = rule["cash"]
    return [r for group in grouped.values() for r in group], rights, used


def normalize(records):
    groups = defaultdict(list)
    for row in records:
        groups[(row["code"], row["dividOperateDate"])].append(row)
    events = []
    for (code, ex), group in sorted(groups.items()):

        def one(key, number=False, group=group, code=code, ex=ex):
            values = {Decimal(r[key]) if number else r[key] for r in group if r[key]}
            if len(values) > 1:
                raise ValueError(f"conflicting distribution {code} {ex} {key} {values}")
            return next(iter(values), Decimal(0) if number else "")

        cash = one("dividCashPsBeforeTax", True)
        gift = one("dividStocksPs", True)
        split = one("dividReserveToStockPs", True)
        register = one("dividRegistDate")
        pay = one("dividPayDate")
        listed = one("dividStockMarketDate")
        for dt in [ex, register] + ([pay] if cash else []) + ([listed] if gift + split else []):
            date.fromisoformat(dt)
        if (
            min(cash, gift, split) < 0
            or not (cash + gift + split)
            or not register < ex
            or (cash and pay < ex)
            or (gift + split and listed < ex)
            or (not cash and any("派" in r["dividCashStock"] for r in group))
        ):
            raise ValueError(f"incomplete distribution {code} {ex}")
        events.append(Action(code, register, ex, pay, listed, cash, gift, split))
    return events
