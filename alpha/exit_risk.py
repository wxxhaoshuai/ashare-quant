"""Post-hoc sensitivity to 20-session exit censoring. Never changes archive labels.

Keep all entry exclusions. When the original exit is unavailable, look only as
far as the end of its own epoch for the next sale-eligible open. Do not bridge
missing bars. Recompute descriptive ranks only, with no refit or promotion.
"""

from math import isclose, isfinite

import numpy as np
import pandas as pd

from alpha import PLAN, endpoint, ledger_check, validation
from alpha.common import guard, read, sha

STAGES = {"validation": "验证期", "recent": "近期复核"}
OUTCOMES = {
    "entry": "入场受限",
    "late": "找到后续开盘",
    "gap": "日线不完整",
    "pending": "分段内未找到开盘",
}
REASONS = {
    "limit_up": "涨停",
    "limit_down": "跌停",
    "risk_warning": "风险警示",
    "special_price_rule": "特殊价格",
    "no_open": "缺可用开盘",
    "": "",
}


def _restriction(row, buy):
    if row is None or not row.open_active:
        return "no_open"
    return endpoint.reason(row.code, row.date, row.open, row.preclose, row.isST, buy)


def trace(path, observed, original, h=20):
    """path starts at the intended buy. None denotes a missing trading day."""
    guard(0 < h < len(path), "复查路径不足")
    first, last = path[0], path[h]
    buy = _restriction(first, True)
    sell = _restriction(last, False)
    expected = "no_open" if "no_open" in (buy, sell) else buy or sell
    guard(original and original == expected, "排除原因与日线不一致")
    guard(isfinite(observed) == (expected != "no_open"), "过滤前端点不符")
    detail = {
        "buy": buy,
        "sell": sell,
        "later": "",
        "days": None,
        "gross": None,
        "difference": None,
    }
    if buy:
        return dict(detail, outcome="entry")
    # The daily adjustment uses the previous close and today's reference.
    adjustment = 1.0
    for i in range(1, len(path)):
        row, prev = path[i], path[i - 1]
        if row is None or row.preclose <= 0 or prev.close <= 0:
            return dict(detail, outcome="gap")
        adjustment *= prev.close / row.preclose
        if i == h and isfinite(observed):
            guard(
                isclose(
                    row.open / first.open * adjustment - 1,
                    observed,
                    abs_tol=1e-11,
                    rel_tol=0,
                ),
                "未过滤收益与日线不符",
            )
        if i <= h or _restriction(row, False):
            continue
        gross = row.open / first.open * adjustment - 1
        return dict(
            detail,
            outcome="late",
            later=row.date,
            days=i - h,
            gross=gross,
            difference=gross - observed if isfinite(observed) else None,
        )
    return dict(detail, outcome="pending")


def _cases(epoch, selected, dates):
    path = ledger_check.BARS[epoch]
    key = "data/" + path.parent.name + "/bars.parquet"
    guard(
        sha(path) == read(path.parent / "manifest.json")["outputs"][key],
        "退出核查日线变化",
    )
    start, stop = dates
    period = [("date", ">=", start), ("date", "<=", stop)]
    days = sorted(pd.read_parquet(path, columns=["date"], filters=period).date.unique())
    indices = {v: i for i, v in enumerate(days)}
    data = pd.read_parquet(
        path,
        filters=period + [("code", "in", selected.code.unique().tolist())],
        columns=["code", "date", "open", "close", "preclose", "open_active", "isST"],
    )
    bars = {(b.code, b.date): b for b in data.itertuples(index=False)}
    guard(len(bars) == len(data), "退出核查日线重复")
    records = []
    for x in selected.itertuples():
        j = indices[x.execute]
        guard(x.signal < x.execute and days[j + 20] == x.end20, "退出核查时钟不符")
        series = [bars.get((x.code, t)) for t in days[j:]]
        sample = trace(series, x.observed20, x.reject20)
        records.append(
            dict(
                index=x.Index,
                epoch=epoch,
                code=x.code,
                signal=x.signal,
                execute=x.execute,
                end=x.end20,
                reason=x.reject20,
                blocked=x.observed20
                if sample["sell"] == "limit_down" and not sample["buy"]
                else np.nan,
                **sample,
            )
        )
    return pd.DataFrame.from_records(records).set_index("index")


def _stats(weekly):
    return weekly.groupby(["epoch", "factor"]).agg(
        n=("residual", "count"),
        ic=("residual", "mean"),
        weeks=("spread", "count"),
        spread=("spread", "mean"),
    )


def review(catalog, weekly):
    root = ledger_check.HERE
    plan = read(PLAN)
    select = [("epoch", "in", list(STAGES))]
    frame = pd.read_parquet(root / "factors.parquet", filters=select)
    labels = pd.read_parquet(root / "labels.parquet", filters=select)
    guard(
        frame[["signal", "code", "epoch"]].equals(labels[["signal", "code", "epoch"]]),
        "退出核查标签错位",
    )
    inputs = labels.assign(execute=frame.execute)
    cases = pd.concat(
        [
            _cases(
                e,
                inputs[(inputs.epoch == e) & (inputs.reject20 != "")],
                plan["epochs"][e],
            )
            for e in STAGES
        ]
    )
    guard(
        cases.index.is_unique
        and set(cases.index) == set(labels.index[labels.reject20 != ""])
        and labels.loc[cases.index, "y20"].isna().all(),
        "不得覆盖已有标签",
    )
    late = cases[cases.outcome == "late"]
    guard(
        late.gross.notna().all()
        and late.buy.eq("").all()
        and (late.later > late.end).all(),
        "延迟开盘无效",
    )
    changed = labels.copy()
    changed.loc[late.index, "y20"] = late.gross
    # Align by original cohort. These variable-horizon outcomes support only
    # a descriptive comparison. Never pass them into the formal 20-day test.
    test = validation.weekly(
        frame, changed, catalog, dict(plan["evaluation"], horizons=[20])
    )
    original = weekly[weekly.epoch.isin(STAGES) & weekly.horizon.eq(20)]
    keys = ["epoch", "factor", "signal"]
    guard(
        original.set_index(keys)
        .sort_index()
        .index.equals(test.set_index(keys).sort_index().index),
        "退出核查分组不符",
    )
    a = _stats(original)
    b = _stats(test)
    result = a.join(b, rsuffix="_late").reset_index()
    rows = []
    for e in STAGES:
        sub = cases[cases.epoch == e]
        delayed = sub[sub.outcome == "late"]
        blocked = sub[(sub.sell == "limit_down") & (sub.buy == "")]
        rows.append(
            {
                "epoch": e,
                "total": len(sub),
                "entry": int(sub.outcome.eq("entry").sum()),
                "late": len(delayed),
                "gaps": int(sub.outcome.eq("gap").sum()),
                "pending": int(sub.outcome.eq("pending").sum()),
                "locked": len(blocked),
                "matched": int(blocked.difference.notna().sum()),
                "down": int(blocked.difference.lt(0).sum()),
                "worst": float(blocked.difference.min())
                if blocked.difference.count()
                else None,
                "longest": int(delayed.days.max()) if len(delayed) else None,
            }
        )
    return rows, cases.reset_index(drop=True), result


def display(cases, result, catalog):
    details = cases.copy()
    details["epoch"] = details.epoch.map(STAGES)
    for k in ("reason", "buy", "sell"):
        details[k] = details[k].map(REASONS)
    details["outcome"] = details.outcome.map(OUTCOMES)
    results = result.assign(
        epoch=result.epoch.map(STAGES),
        name=result.factor.map({k: v["name"] for k, v in catalog.items()}),
    )
    ordered = [
        "epoch",
        "code",
        "signal",
        "execute",
        "end",
        "reason",
        "blocked",
        "buy",
        "sell",
        "later",
        "days",
        "gross",
        "difference",
        "outcome",
    ]
    guard(set(ordered) == set(details), "退出核查明细列变化")
    details = details[ordered]
    details.columns = [
        "时期",
        "证券",
        "信号日",
        "拟买入日",
        "原定卖出日",
        "原排除理由",
        "原日跌停开盘计价毛收益率",
        "买入限制",
        "卖出限制",
        "后续开盘日",
        "延迟交易日",
        "延迟毛收益率",
        "毛收益率差",
        "核对结果",
    ]
    expected = [
        "epoch",
        "factor",
        "n",
        "ic",
        "weeks",
        "spread",
        "n_late",
        "ic_late",
        "weeks_late",
        "spread_late",
        "name",
    ]
    guard(set(results) == set(expected), "退出核查影响列变化")
    results = results[expected]
    results.columns = [
        "时期",
        "因子",
        "原控制后周数",
        "原控制后相关",
        "原组差周数",
        "原前后组差",
        "补入后控制后周数",
        "补入后控制后相关",
        "补入后组差周数",
        "补入后前后组差",
        "名称",
    ]
    return details, results
