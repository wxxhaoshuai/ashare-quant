"""Attribution describes realized simulated paths. It cannot isolate a causal timing premium."""

import itertools
from statistics import median

from reconcile import checked
from regime.review import compare

ARMS = {"peaks_leader": "强势股组合", "peaks_price": "AI 价量组合"}
SCENARIOS = {"standard": "标准成本", "double": "双倍成本", "prefunded": "仅用已有现金"}
NAMES = {"rise": "偏强", "mixed": "震荡", "fall": "偏弱", "stress": "急跌或深回撤"}
REASONS = {
    "peak": "距近 60 个交易日的收盘高点回落至少 10%，触发优先预警。即使最近几天走平，仍可能处于深回撤。",
    "volatile": "近 20 个交易日跌幅至少 5%，同期年化波动率达到 30% 或更高。",
    "aligned_up": "指数高于 120 日均线，近 20 个交易日上涨，至少六成入选股票站上各自的 60 日均线。",
    "aligned_down": "指数低于 120 日均线，近 20 个交易日下跌，至多四成入选股票站上各自的 60 日均线。",
    "divided": "没有触发急跌或深回撤，趋势、近期涨跌和个股强弱也没有一致达到偏强或偏弱条件。",
}


def event_summary(weeks, diagnostic):
    result = {}
    for key in NAMES:
        rows = [z for r, z in zip(weeks, diagnostic, strict=True) if r["state"] == key]
        values = [z for z in rows if z["event"] is not None]
        result[key] = {
            "n": len(rows),
            "matured": len(values),
            "events": sum(z["event"] for z in values),
            "median": median(z["forward"] for z in values) if values else None,
        }
    return result


def attribution(weeks, panel):
    def gains(account):
        v = [w["opening"] for w in account["weekly"]] + [account["full"]["end_fen"]]
        checked(
            v[0] == account["full"]["start_fen"] and len(v) == len(weeks) + 1, "attribution start"
        )
        return [b - a for a, b in itertools.pairwise(v)]

    off, on = gains(panel["off"]), gains(panel["on"])

    def total(where):
        base = sum(off[i] for i in where)
        actual = sum(on[i] for i in where)
        return {"n": len(where), "off": base, "on": actual, "diff": actual - base}

    states = {k: total([i for i, r in enumerate(weeks) if r["state"] == k]) for k in NAMES}
    sides = {
        "negative": total([i for i, x in enumerate(off) if x < 0]),
        "positive": total([i for i, x in enumerate(off) if x >= 0]),
    }
    pairs = {mode: compare(panel["on"], panel[mode]) for mode in ("off", "flat")}
    for split in [states, sides]:
        checked(
            sum(r["diff"] for r in split.values()) == pairs["off"]["extra_profit_fen"]
            and sum(r["n"] for r in split.values()) == len(weeks),
            "attribution difference",
        )
    return {"states": states, "sides": sides, "pairs": pairs}


def activity(study):
    return {
        k: {s: attribution(study["weeks"], panel) for s, panel in scenarios.items()}
        for k, scenarios in study["result"].items()
    }


def pct(x):
    return f"{x:+.2%}".replace("-", "−")


def note(w):
    # Whitelist only same-day information. No future labels, personal balances or orders.
    return f"""# 沪深 300 课堂练习 · {w["signal"]} 收盘

请像给初学者讲课一样，只用下面的四条资料，解释为什么规则把这一周归为「{NAMES[w["state"]]}」。用不超过三句话回答，每个理由标注资料编号。区分已经发生的下跌与未来风险。资料不能回答的问题请说不知道。不要调用后续行情、编造新闻或给出买卖指令。

- [1] 沪深 300 价格指数收于 {w["level"]:.2f} 点，120 日均值 {w["mean"]:.2f} 点，偏离 {pct(w["gap"])}。
- [2] 近 20 个交易日涨跌 {pct(w["change"])}，同期年化波动率 {w["vol"]:.2%}。近 60 个交易日最高收盘 {w["high"]:.2f} 点，当前较高点回落 {w["drop"]:.2%}。
- [3] 信号日沪深 300 成分股中有 {w["eligible"]} 只通过历史长度、交易状态和流动性等筛选，其中 {w["above"]} 只高于各自 60 日均线，占 {w["breadth"]:.2%}。
- [4] 本地试验按优先顺序判断。{REASONS[w["reason"]]} 规则比较用未四舍五入的指标。

本材料仅供解释本地周度指标。没有向任何模型发送数据，不能用模型解说评价历史收益。
"""
