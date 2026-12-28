"""Self-contained page and non-executable CSVs. Balances in integer fen, rates in fractions."""

from collections import defaultdict

from phase_reports import csv_text, html, publish, safe_cell
from quality import ARMS, DRIVERS, HOME, READS, RISKS, SCOPES, STRENGTH
from quality.account import REASONS
from quality.build import PUBLICATION, encoded
from quality.packets import packet
from reconcile import checked


def metrics(s):
    # Never reward a rule that took no positions, even in a cash-only subwindow.
    if s["active"]:
        return s
    ignore = (
        "total",
        "cagr",
        "drawdown",
        "within",
        "doubled",
        "hit",
        "peak",
        "trough",
        "max_gain",
        "breach",
        "touch",
        "high_day",
        "volatility",
        "same_exposure",
        "same_cagr",
        "hits",
        "breaks",
    )
    return {k: (None if k in ignore else v) for k, v in s.items()}


def parts(rows, keys):
    return [[x[k] for k in keys] for x in rows]


def workbook(angle):
    """Produce a compact display structure. Preserve the unrounded equity curve."""
    data = {k: v for k, v in angle.items() if k != "groups"}
    data.update(
        arms=ARMS,
        scopes=SCOPES,
        drivers=DRIVERS,
        levels=STRENGTH,
        risks=RISKS,
        reasons=REASONS,
        groups={},
    )
    for scope, b in angle["groups"].items():
        group = {k: v for k, v in b.items() if k not in ("accounts", "random")}
        group["random"] = {
            k: {
                "summary": val["summary"],
                "returns": [x["total"] for x in val["draws"]],
            }
            for k, val in b["random"].items()
        }
        group["accounts"] = {}
        for cost, accounts in b["accounts"].items():
            table = {}
            for a, run in accounts.items():
                s = metrics(run["summary"])
                ref = [1.0, *[x["baseline"] for x in run["nav"]]]
                checked(data.setdefault("benchmark", ref) == ref, "基准曲线不同")
                table[a] = {
                    "summary": s,
                    "holdings": [0, *[x["positions"] for x in run["nav"]]],
                    "equity": [s["start_fen"], *[x["equity"] for x in run["nav"]]],
                    "same": [1.0, *[x["matched"] for x in run["nav"]]],
                    "exposure": [
                        0,
                        *[round(x["market"] / x["equity"], 7) for x in run["nav"]],
                    ],
                    "trials": [metrics(x) for x in run["windows"]],
                    "trades": {x["key"]: x for x in run["trades"]},
                }
            group["accounts"][cost] = table
        data["groups"][scope] = group
    return data


def sheet(header, rows):
    lines = [header]
    for r in rows:
        checked(len(r) == len(header), "导出列数不符")
        lines.append([safe_cell(v) for v in r])
    return csv_text(lines)


def event_csv(groups):
    header = [
        "口径",
        "事件",
        "题号",
        "证券代码",
        "简称",
        "披露日",
        "报告期",
        "预期截至日",
        "预期_分",
        "预告下界_分",
        "预告上界_分",
        "门槛_分",
        "经营证据",
        "驱动",
        "风险",
        "判断",
        "待核问题",
        "原始引句号",
        "句号有效",
        "复核备注",
        "原文复读",
        "遮盖残留",
        "入组",
        "参考周",
        "市场环境",
        "行业快照",
        "行业",
        "排名",
        "参评行业数",
        "次日",
        "5日超额",
        "20日截止",
        "20日个股",
        "20日指数",
        "20日超额",
        "20日缺失原因",
        "60日超额",
        "60日缺失原因",
        "财报日",
        "数据可用日",
        "实际利润_分",
        "预告兑现",
        "次年同期",
        "次年数据可用日",
        "次年利润_分",
        "利润上升",
        "资料路径",
        "文件SHA256",
    ]
    rows = []
    quotes = []
    for scope, g in groups.items():
        for x in g["events"]:
            c = x["context"] or {}
            fin = x["settlement"] or {}
            after = x["next_year"] or {}
            w = x["windows"]
            mid = w["20"]
            rows.append(
                [
                    SCOPES[scope],
                    x["key"],
                    x["alias"],
                    x["code"],
                    x["name"],
                    x["date"],
                    x["period"],
                    x["cutoff"],
                    x["expected"],
                    x["low"],
                    x["high"],
                    x["threshold"],
                    x["strength"],
                    DRIVERS[x["driver"]],
                    RISKS[x["risk"]],
                    x["view"],
                    x["question"],
                    x["as_returned"],
                    x["address_ok"],
                    x["audit"],
                    x["evidence_note"],
                    x["mask_note"],
                    x["arms"],
                    c.get("signal"),
                    c.get("state"),
                    c.get("industry_date"),
                    c.get("industry"),
                    c.get("industry_rank"),
                    c.get("ranked"),
                    mid["entry"],
                    w["5"]["excess"],
                    mid["exit"],
                    mid["stock"],
                    mid["market"],
                    mid["excess"],
                    mid["reason"],
                    w["60"]["excess"],
                    w["60"]["reason"],
                    fin.get("date"),
                    fin.get("available"),
                    fin.get("actual"),
                    fin.get("within_range"),
                    after.get("period"),
                    after.get("known_day"),
                    after.get("profit"),
                    after.get("higher"),
                    x["file"],
                    x["sha"],
                ]
            )
            for quote in x["cited"]:
                quotes.append(
                    [
                        x["key"],
                        x["name"],
                        quote["index"],
                        quote["page"],
                        quote["quote"],
                        x["file"],
                    ]
                )
    return {
        "quality_events.csv": sheet(header, rows),
        "quality_quotes.csv": sheet(
            ["事件", "简称", "段号", "页码", "规范化原文", "资料路径"], quotes
        ),
    }


FORMAT = {
    "trades": (
        "key code notice entry reference target qty reserve reason buy_fen sale_fen fees distribution bonus exit planned_exit days pnl_fen sell_rejects marked_fen",
        "事件 代码 披露日 计划入场 前收_分 预算_分 委托候选股数 预留_分 开仓结果 买入_分 卖出_分 费用_分 分红净额_分 送转股数 退出日 原定退出日 持有交易日 损益_分 卖出拒单次数 期末盯市_分",
    ),
    "nav": (
        "date equity market cash receivable positions baseline matched",
        "日期 账户权益_分 股票市值_分 现金_分 应收_分 持仓数 满仓指数净值 近似同仓位指数净值",
    ),
    "orders": (
        "key date signal code requested filled price commission impact transfer stamp cash ceiling capacity reason",
        "事件 委托日 决策日 代码 申请数量 成交数量 成交或参考价_分 佣金_分 滑点_分 过户费_分 印花税_分 余额_分 预留限价_分 流动性上限_分 委托结果",
    ),
    "flows": (
        "key date code shares delta gross reserve pay listed",
        "事件 除权日 代码 原有股数 新增股数 毛分红_分 预留税款_分 支付日 新股上市日",
    ),
    "positions": (
        "date code shares sellable price value",
        "日期 代码 股数 可卖股数 收盘_分 市值_分",
    ),
    "windows": (
        "first last eligible filled active end_fen total drawdown within doubled hit open_dd upper_dd",
        "开始 结束 备选数 买入笔数 有成交 期末权益_分 累计收益 收盘最大回撤 收盘回撤未超限 期末翻倍 同时达标 开收盘最大回撤 日线上界",
    ),
    "accounts": (
        "first last active eligible filled closed winners win end_fen total cagr drawdown peak trough exposure fees_fen distribution_fen benchmark same_exposure active_windows windows hits open_dd upper_dd",
        "开始 结束 有成交 备选数 买入笔数 平仓笔数 盈利笔数 净胜率 期末权益_分 累计收益 净年化 收盘最大回撤 峰值日 低点日 平均仓位 费用_分 净分红_分 满仓指数累计 近似同仓位指数累计 有成交窗口 全部窗口 同时达标窗口 开收盘最大回撤 日线上界",
    ),
}


def account_csv(groups):
    by = defaultdict(list)
    random = []
    for scope, g in groups.items():
        for cost, books in g["accounts"].items():
            for a, run in books.items():
                for kind, (keys, _) in FORMAT.items():
                    rows = (
                        [metrics(run["summary"])] if kind == "accounts" else run[kind]
                    )
                    if kind == "windows":
                        rows = [metrics(x) for x in rows]
                    for record in parts(rows, keys.split()):
                        by[kind].append([SCOPES[scope], a, cost, *record])
        for pair, value in g["random"].items():
            for draw in parts(
                value["draws"],
                [
                    "index",
                    "eligible",
                    "filled",
                    "final_fen",
                    "total",
                    "drawdown",
                    "exposure",
                ],
            ):
                random.append([SCOPES[scope], pair, *draw])
    files = {
        f"quality_{t}.csv": sheet(["口径", "分组", "费用倍数", *head.split()], by[t])
        for t, (_, head) in FORMAT.items()
    }
    files["quality_random.csv"] = sheet(
        [
            "口径",
            "对照",
            "序号",
            "候选数",
            "成交笔数",
            "期末权益_分",
            "全期净收益",
            "回撤",
            "平均仓位",
        ],
        random,
    )
    return files


def risk_files(data):
    check = data["intraday"]
    one, five = check["one"], check["five"]
    records = []
    for day, items in five["audit"].items():
        for code, z in items.items():
            records.append(
                [day, code, z["first"], z["high"], z["low"], z["close"], z["volume"]]
            )
    outputs = {
        "quality_5m_checks.csv": sheet(
            [
                "日期",
                "证券",
                "首笔减日开盘_分",
                "最高价差_分",
                "最低价差_分",
                "收盘价差_分",
                "成交量差_股",
            ],
            records,
        )
    }
    if not one["verified"]:
        return outputs
    high = one["peak_fen"]
    levels = [
        [one["date"], t, v, high, (high - v) / high, 4 * (high - v) > high]
        for t, v in zip(one["time"], one["equity"], strict=True)
    ]
    outputs["quality_minutes.csv"] = sheet(
        ["日期", "时刻", "统计预期A组权益_分", "已知高点_分", "较高点回撤", "超过25%"],
        levels,
    )
    cols = [
        "日期",
        "时刻",
        "证券",
        "持有股数",
        "分钟末价格_分",
        "证券市值_分",
        "当分钟成交量_股",
    ]
    rows = [
        [
            one["date"],
            one["low_time"],
            r["code"],
            r["shares"],
            r["price_fen"],
            r["value_fen"],
            r["volume"],
        ]
        for r in one["components"]
    ]
    rows.append(
        [
            one["date"],
            one["low_time"],
            "现金及应收",
            None,
            None,
            one["net_cash_fen"],
            None,
        ]
    )
    checked(sum(x[5] for x in rows) == one["low_fen"], "低点价值与账本差异")
    outputs["quality_low.csv"] = sheet(cols, rows)
    return outputs


def files(data):
    view = workbook(data)
    groups = data["groups"]
    outputs = {
        "quality.html": html(HOME, view),
        "quality.json": encoded(view),
        **account_csv(groups),
        **event_csv(groups),
        **risk_files(data),
    }
    for scope, g in groups.items():
        outputs[f"quality_packet_{scope}.txt"] = packet(g["events"])
        outputs[f"quality_ratings_{scope}.txt"] = (READS / f"{scope}.txt").read_text(
            encoding="utf-8"
        )
    return outputs


def render(data, verify=False):
    return publish(files(data), PUBLICATION, verify)
