"""Read-only P0 pulse. Reuse the existing 20-day definitions without changing the weekly picks."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from alpha.common import guard
from alpha.safeguard import SESSION, SIGNAL
from flow import pressure
from flow.credit import measure
from forward import BENCH, credit, daily
from p0 import combos, resilience
from p0 import credit as robust_credit

RECEIPTS = {
    SIGNAL: "08fe363aa5badb75efb6702e09abfef86a82da6b31a28adb36c3858ed721fce0",
    SESSION: "e834e7d3a598d01485539a997bf61893a2e7e75b5afe11b10e84da6bacd81670",
}


def panel_for(day, codes, prices):
    """Only prices through close D and exchange purchases through D-1 are visible."""
    days = credit.days_for(day) + [day]
    bars, _, _ = daily.read(SIGNAL)
    bars = bars[bars.date.isin(days) & bars.code.isin(codes)]
    guard(
        days[-2:] == [SIGNAL, SESSION] if day == SESSION else day == SIGNAL,
        "日期超出本次计划",
    )
    fields = {
        "o": "open",
        "c": "close",
        "h": "high",
        "prev": "preclose",
        "active": "tradestatus",
        "volume": "volume",
        "low": "low",
        "amount": "amount",
    }
    if day == SESSION:
        guard(set(prices) == set(codes) | {BENCH}, "周一行情不足")
        prev = dict(
            zip(
                bars.loc[bars.date.eq(SIGNAL), "code"],
                bars.loc[bars.date.eq(SIGNAL), "close"],
                strict=True,
            )
        )
        rows = []
        for c in codes:
            (ref, op, hi, lo, last), volume, amount = prices[c]
            guard(
                ref == prev[c]
                and volume > 0
                and amount > 0
                and 0 < lo <= min(op, last) <= max(op, last) <= hi,
                "周一行情变化 " + c,
            )
            rows.append(
                {
                    "code": c,
                    "date": day,
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": last,
                    "preclose": ref,
                    "volume": volume,
                    "amount": amount,
                    "tradestatus": True,
                }
            )
        bars = pd.concat(
            [bars[list(fields.values()) + ["date", "code"]], pd.DataFrame(rows)],
            ignore_index=True,
        )
    else:
        guard(prices is None, "不应向周五传入周一行情")
    grid = pd.MultiIndex.from_product([days, codes], names=["date", "code"])
    flat = bars.set_index(["date", "code"]).reindex(grid)
    guard(
        len(flat) == len(bars) == 300 * 22 and flat.tradestatus.notna().all(),
        "日线网格异常",
    )
    p = SimpleNamespace(
        days=days,
        codes=codes,
        t={d: i for i, d in enumerate(days)},
        j={c: i for i, c in enumerate(codes)},
    )
    for attr, field in fields.items():
        arr = (
            flat[field]
            .to_numpy(dtype=bool if attr == "active" else float)
            .reshape(len(days), len(codes))
        )
        setattr(p, attr, arr)
    return p


def evaluate(day, plan, prices=None):
    codes = sorted(plan["stocks"])
    p = panel_for(day, codes, prices)
    values, note, fingerprint = credit.collect(day, fetch=False)
    guard(
        fingerprint == RECEIPTS[day]
        and values.date.max() == p.days[-2]
        and values.date.min() == p.days[0],
        "融资凭证或滞后日期不符",
    )
    flow, scope, _ = measure(p, day, codes, values, note)
    guard(flow.code.tolist() == codes, "融资顺序错误")
    daily_pressure = pressure.daily(
        *(v[-20:].T for v in (p.h, p.low, p.c, p.prev, p.amount, p.active))
    )
    idx = pd.DataFrame(
        {"t": p.t[day], "j": range(len(codes)), "code": codes, "signal": day}
    )
    factors, detail = resilience.build(values, p, idx)
    trimmed = robust_credit.build(values, p, idx)
    factors["signal"] = day
    factors["f_fraction"] = flow.buy_share
    factors["c_trim"] = trimmed.c_trim
    pair = combos.pressure(factors, detail)
    out = pd.concat(
        [flow, daily_pressure[["label", "p1", "p2", "p3", "p4"]], pair], axis=1
    )
    out["both"] = out.label.eq(1) & out.financing.eq(1) & out.sensitivity.eq(1)
    if day == SIGNAL:
        source = pd.DataFrame([plan["stocks"][code] for code in codes])
        for key in (
            "label",
            "financing",
            "sensitivity",
            "buy_share",
            "balance_alert",
            "both",
        ):
            guard(
                np.array_equal(
                    out[key].to_numpy(float),
                    source[key].to_numpy(float),
                    equal_nan=True,
                ),
                "未复现原有周五结果 " + key,
            )
    facts = {
        "signal": day,
        "start": p.days[-20],
        "first": p.days[-21],
        "last": p.days[-2],
        "alerts": scope["alerts"],
        "receipt": fingerprint,
        "covered": scope["matched"],
        "median": scope["median"],
        "eligible": int(out.eligible_pair.sum()),
        "positive": int(out.label.eq(1).sum()),
        "active": int(out.financing.eq(1).sum()),
        **{col: int(out[col].sum()) for col in ("both", "plain_pair", "strict_pair")},
    }
    return out.set_index("code"), facts


def overlay(plan, prices, held):
    table, meta = evaluate(SESSION, plan, prices)
    rows = {}
    for code, r in table.iterrows():
        if code[3:] not in held:
            continue
        rows[code[3:]] = {
            "pressure": int(r.label),
            "blocks": [
                int(r[f"p{i}"]) if pd.notna(r[f"p{i}"]) else None for i in range(1, 5)
            ],
            "credit": int(r.financing),
            "sensitivity": int(r.sensitivity),
            "share": float(r.buy_share) if pd.notna(r.buy_share) else None,
            "both": bool(r.both),
            "eligible": bool(r.eligible_pair),
            "strict": bool(r.strict_pair),
            "balance_alert": bool(r.balance_alert),
        }
    guard(set(rows) == set(held), "观察组对不上持仓")
    return {"meta": meta, "rows": rows}
