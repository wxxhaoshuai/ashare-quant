"""Same recent rankings and execution model, changing only the pre-trade candidate pool."""

from collections import Counter, defaultdict
from copy import copy

import pandas as pd

from flow import OUT
from flow.accounts import FIELDS, campaign
from flow.archive import SCENARIOS, book_inputs, read_entry
from growth.design import load
from ingest import sha
from ledger import tradable_qty
from reconcile import checked

MODELS = ("price", "combined")
POOLS = ("full", "complete", "high")
COLUMNS = [*FIELDS, *MODELS]
REJECTED = {
    "cash",
    "cash_reserve",
    "limit_up",
    "limit_down",
    "suspended",
    "special_price_rule",
    "liquidity",
    "converted",
    "risk_warning",
    "buy_limit",
    "unavailable_shares",
    "invalid_lot",
}


class _Subset:
    """Combine the original dated membership with the pre-existing financing observation."""

    def __init__(self, universe, eligible):
        self.universe = universe
        self.eligible = eligible

    def members(self, session, known_by):
        universe = self.universe.members(session, known_by)
        allowed = self.eligible[known_by, session]
        checked(allowed.issubset(universe), "融资候选不属于调仓日历史名单")
        return tuple(c for c in universe if c in allowed)


def _validated(m, observations):
    checked(
        observations.columns.is_unique and {*COLUMNS, "financing"} <= set(observations),
        "缺少候选字段",
    )
    z = observations[[*COLUMNS, "financing"]].copy()
    # A descriptive final snapshot may accompany the scored rows but can never trade.
    snapshot = z.signal.eq(m.days[-1])
    checked(z.loc[snapshot, "execute"].eq("").all(), "末日快照不能有执行日")
    z = z[~snapshot].sort_values(["t", "j"]).reset_index(drop=True)
    checked(
        z.financing.isin([-1, 0, 1, 2]).all()
        and not pd.api.types.is_bool_dtype(z.financing),
        "融资分组异常，缺失必须标为 2",
    )
    source = OUT / "scores.parquet"
    checked(sha(source) == load(OUT / "fits.json")["sha256"], "原始模型评分变化")
    ref = pd.read_parquet(source, columns=COLUMNS, filters=[("sample", "=", "recent")])
    ref = ref.sort_values(["t", "j"]).reset_index(drop=True)
    checked(
        z.t.nunique() == 100
        and len(z) == len(ref)
        and all(z[k].eq(ref[k]).all() for k in COLUMNS)
        and not z[COLUMNS].isna().any().any(),
        "近期名单、时点或模型分数不符",
    )
    return z


def _pool(m, z, mode):
    if mode == "full":
        return m, z
    checked(mode in ("complete", "high"), "未知融资观察组")
    keep = z.financing.eq(1) if mode == "high" else z.financing.ne(2)
    subset = z.loc[keep]
    eligible = {}
    for (signal, day), g in z.groupby(["signal", "execute"], sort=False):
        week = g.loc[keep.loc[g.index]]
        available = sum(min(4, n) for name, n in Counter(week.industry).items() if name)
        checked(
            available >= 20,
            f"{mode} {signal} 可选 {len(week)} 只，按行业限制最多 {available} 只，"
            "不足 20 只。停止回放，不使用全池替代",
        )
        eligible[signal, day] = frozenset(week.code)
    view = copy(m)
    view.universe = _Subset(m.universe, eligible)
    return view, subset


def _check_reference(key, scenario, result, book, inputs):
    folder = OUT / "ledgers" / "recent" / key / scenario
    receipt = folder / "receipt.json"
    registry = load(OUT / "completed.json")["files"]
    checked(sha(receipt) == registry[str(receipt.relative_to(OUT))], "原始账本指纹变化")
    checked(read_entry(folder, inputs) == result, "全池结果与近期存档不同")
    for name, rows in book.items():
        old = pd.read_parquet(folder / (name + ".parquet"))
        checked(
            old.equals(pd.DataFrame(rows)),
            f"全池与原始流水不一致 {key}/{scenario}/{name}",
        )


def _check_positions(m, scores, key, book):
    """Rebuild the picks from pre-trade holdings, never predicting fills with closing data."""
    held = defaultdict(dict)
    targets = defaultdict(list)
    orders = defaultdict(list)
    for h in book["holdings"]:
        held[h["date"]][h["code"]] = h["shares"]
    for name, lookup in (("targets", targets), ("orders", orders)):
        for r in book[name]:
            lookup[r["date"]].append(r)
    rankings = {}
    for day, g in scores.groupby("execute", sort=False):
        rankings[day] = sorted(
            zip(g.code, g.industry, g[key], strict=True), key=lambda r: (-r[2], r[0])
        )
    checked(list(rankings) == [s["date"] for s in book["schedule"]], "调仓周历不一致")
    for s in book["schedule"]:
        day, signal = s["date"], s["signal"]
        before = held[signal]
        ranked = rankings[day]
        checked(len(ranked) == s["eligible"], "融资可选股票数不符")
        retain = [r for r in ranked[:60] if r[0] in before]
        selected = []
        sectors = Counter()
        for code, sector, _ in [*retain, *ranked]:
            if sector and code not in selected and sectors[sector] < 4:
                selected.append(code)
                sectors[sector] += 1
                if len(selected) == 20:
                    break
        basket = targets.pop(day, [])
        checked(
            len(selected) == 20 and selected == [r["code"] for r in basket],
            "保留优先、行业上限或融资选股次序异常 " + day,
        )
        budget = int(s["prior_equity"] * s["exposure"] / 20)
        wanted = {c: -n for c, n in before.items() if c not in selected}
        for r in basket:
            code = r["code"]
            px = m.panel.close(m.panel.t[signal], code)
            qty = before.get(code, 0)
            band = bool(
                qty and budget > 0 and abs(budget - qty * px) < s["prior_equity"] * 0.01
            )
            diff = 0 if band else budget // px - qty
            shares = (
                tradable_qty(code, diff)
                if diff > 0
                else -tradable_qty(code, -diff, qty)
            )
            checked(
                (
                    r["signal"],
                    r["existing"],
                    r["target_value"],
                    r["price"],
                    r["band"],
                    r["requested"],
                )
                == (signal, qty, budget, px, band, shares),
                "持仓、免调区或目标手数异常 " + day,
            )
            if shares:
                wanted[code] = shares
        for tx in orders.pop(day, []):
            n = tx["requested"]
            checked(
                wanted.pop(tx["code"], None) == n and tx["signal"] == signal,
                "委托与信号不符 " + day,
            )
            if tx["filled"]:
                checked(
                    tx["filled"] == n and tx["reason"] == "filled",
                    "成交明细不符 " + day,
                )
            else:
                checked(
                    tx["reason"] in REJECTED
                    and not any(
                        tx[k] for k in ("stamp", "transfer", "impact", "commission")
                    ),
                    "拒单原因或费用异常 " + day,
                )
        checked(not wanted, "应提交的调仓单缺失 " + day)
    checked(not targets and not orders, "出现调仓日外订单")


def run(m, observations):
    """Produce 18 continuous accounts without mutating the market or original score files."""
    z = _validated(m, observations)
    selections = {pool: _pool(m, z, pool) for pool in POOLS}
    inputs = book_inputs(OUT)
    results, books = {}, {}
    for model in MODELS:
        results[model] = {}
        books[model] = {}
        for pool, (view, group) in selections.items():
            scores = group[[*FIELDS, model]]
            results[model][pool] = {}
            books[model][pool] = {}
            for mode in SCENARIOS:
                result, book = campaign(view, scores, model, mode, recent=True)
                if pool == "full":
                    _check_reference(model, mode, result, book, inputs)
                _check_positions(m, scores, model, book)
                results[model][pool][mode] = result
                books[model][pool][mode] = book
    return results, books
