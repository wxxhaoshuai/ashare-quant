"""Prepare integer orders using the last completed week only. No future prices."""

import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from forward.clock_cn import shift, weekly
from forward.util import check, read
from ledger import fen, tradable_qty

NAMES = {"price": "AI 量价", "combined": "AI 多因子", "defensive": "低波动趋势"}
POLICY = Path(__file__).with_name("policy.json")


def policy():
    cfg = read(POLICY)
    validate_policy(cfg)
    return cfg


def validate_policy(cfg):
    check(
        cfg["paper_only"] is True and cfg["version"] == "weekly-forward-1",
        "只支持模拟账户",
    )
    check(
        0 < len(cfg["profiles"]) <= len(NAMES)
        and set(cfg["profiles"]) <= set(NAMES)
        and len(set(cfg["profiles"])) == len(cfg["profiles"]),
        "账户组配置有误",
    )
    check(
        type(cfg["capital_cny"]) is int and 0 < cfg["capital_cny"] <= 10**9,
        "模拟本金超出范围",
    )
    check(
        (cfg["drawdown_pct"], cfg["goal_multiple"], cfg["goal_months"]) == (25, 2, 24)
        and 0 < cfg["weight_pct"] <= 98
        and 1 <= cfg["positions"] <= 20
        and 1 <= cfg["industry_limit"] <= 4
        and 0 <= cfg["band_pct"] <= 2
        and 0 < cfg["adv_bps"] <= 20
        and 0 <= cfg["keep_rank"] <= 100,
        "组合或回撤约束不符",
    )
    check(
        5 <= cfg["poll_seconds"] <= 20
        and 1 <= cfg["max_quote_age"] <= 30
        and 5 <= cfg["max_quote_gap"] <= 60
        and cfg["match_until"] == "10:00:00"
        and 1 <= cfg["participation_pct"] <= 10
        and (cfg["commission_bps"], cfg["commission_floor_cny"], cfg["slippage_bps"])
        == (3, 5, 5),
        "数据时钟、费用或撮合约束不符",
    )


def check_plan(p):
    cfg = p["policy"]
    validate_policy(cfg)
    check(
        weekly(p["signal"]) and shift(p["signal"]) == p["session"],
        "仅允许上个完整周收盘后首个交易日的计划",
    )
    check(
        p["details"]["fit"] <= p["signal"]
        and p["details"]["index_close"] > 0
        and p["details"]["membership_day"] <= p["signal"]
        and p["details"]["industry_day"] <= p["signal"]
        and p["credit"]["last"] < p["signal"],
        "计划输入日期有误",
    )
    rows = p["stocks"]
    check(len(set(rows)) == len(rows) >= cfg["positions"], "股票池不足")
    for code, r in rows.items():
        check(
            re.fullmatch(r"(?:sh\.6|sz\.[03])\d{5}", code)
            and code == r["code"]
            and type(r["close"]) is int
            and r["close"] > 0
            and r["industry"]
            and r["name"]
            and r["adv20"] >= 50_000_000,
            "股票池无效 " + code,
        )
        for k in cfg["profiles"]:
            check(
                isinstance(r[k], (float, int)) and abs(r[k]) < 10000,
                "模型得分无效 " + code,
            )
    return p


def choose(rows, arm, positions, cfg):
    names = sorted(rows, key=lambda c: (-rows[c][arm], c))
    keep = [c for c in names[: cfg["keep_rank"]] if c in positions]
    selected = []
    counts = Counter()
    for code in keep + [c for c in names if c not in keep]:
        sector = rows[code]["industry"]
        if not sector or counts[sector] >= cfg["industry_limit"]:
            continue
        selected.append(code)
        counts[sector] += 1
        if len(selected) == cfg["positions"]:
            break
    check(len(selected) == cfg["positions"], "行业约束后不足目标持股数")
    return selected


def allowance(cfg, equity, peak, arm, strong):
    """Same 25% floor as the research model, with integer cash and a guard on all sleeves."""
    check(0 < equity <= peak, "权益或高点无效")
    cap = equity * cfg["weight_pct"] // 100
    if arm == "defensive" and not strong:
        cap //= 2
    limit = cfg["drawdown_pct"]
    room = (equity * 100 - (100 - limit) * peak) // limit
    return min(cap, max(0, room))


def decide(plan, arm, book):
    cfg = plan["policy"]
    rows = plan["stocks"]
    positions = book["positions"]
    held = set(positions)
    equity = book["cash"] + sum(pos["qty"] * pos["mark"] for pos in positions.values())
    peak = max(equity, book["peak"])
    cap = allowance(cfg, equity, peak, arm, plan["details"]["index_above_ma120"])
    if book["breached"]:
        cap = 0
    picks = choose(rows, arm, held, cfg)
    target = cap // cfg["positions"]
    codes = sorted(held - set(picks)) + picks
    orders = []
    targets = []
    for c in codes:
        ref = rows.get(c) or plan.get("marks", {}).get(c)
        check(ref and ref["close"] > 0, "缺少留仓股信号日原始收盘 " + c)
        px = ref["close"]
        qty = positions[c]["qty"] if c in positions else 0
        want = target if c in picks else 0
        band = (
            qty > 0
            and want > 0
            and abs(want - qty * px) * 100 < equity * cfg["band_pct"]
        )
        gap = 0 if band else want // px - qty
        change = tradable_qty(c, abs(gap), qty if gap < 0 else None) * (
            1 if gap >= 0 else -1
        )
        capacity = fen(Decimal(str(ref["adv20"])) * cfg["adv_bps"] / 10000)
        check(capacity >= 0, "成交容量错误")
        if c in picks:
            targets.append(
                {
                    "code": c,
                    "qty": qty + change,
                    "delta": change,
                    "reference": px,
                    "target_fen": want,
                    "rank": len(targets) + 1,
                    "band": band,
                    "below_lot": want > 0 and not qty and not change,
                }
            )
        if change:
            orders.append(
                {
                    "code": c,
                    "side": "buy" if change > 0 else "sell",
                    "reference": px,
                    "requested": abs(change),
                    "filled": 0,
                    "value": 0,
                    "fees": 0,
                    "capacity": capacity,
                    "status": "open",
                    "reason": "等待交易日",
                    "id": f"{plan['session']}/{arm}/{c}",
                }
            )
    # Sales and buys use one fixed priority; fills cannot rerank the original list.
    orders.sort(key=lambda o: o["side"] == "buy")
    return {
        "equity_at_signal": equity,
        "cap": cap,
        "targets": targets,
        "orders": orders,
    }
