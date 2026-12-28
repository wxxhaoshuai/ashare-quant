"""Human and machine readable exports of a single checked study. Fully offline."""

import csv
import io
import json

from growth.design import load
from growth.report import atomic
from ingest import sha, write_json
from reconcile import checked
from regime import HERE, OUT, REPORTS, RULES
from regime.analysis import (
    ARMS,
    NAMES,
    REASONS,
    SCENARIOS,
    activity,
    event_summary,
    note,
    pct,
)
from regime.forward import latest, most_recent_week
from regime.review import check_series, portfolios
from regime.state import snapshot
from regime.study import DATA

RECEIPT = OUT / "reports.json"


def sheet(rows):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerows(rows)
    return "\ufeff" + f.getvalue()


def export_weeks(study):
    yield [
        "收盘信号日",
        "下次执行日",
        "状态",
        "规则说明",
        "指数",
        "120日均线",
        "偏离",
        "20日涨跌",
        "60日高点",
        "距高点回落",
        "年化波动率",
        "站上60日均线家数",
        "可投家数",
        "占比",
        "环境上限",
        "已成熟训练周数",
        "训练观察截止",
        "模型预警分数",
        "历史频率",
        "未来20日终点_仅复盘",
        "未来20日内跌5%_仅复盘",
        "20日收益_仅复盘",
    ]
    for r, z in zip(study["weeks"], study["diagnostic"], strict=True):
        yield [
            r["signal"],
            r["execute"],
            NAMES[r["state"]],
            REASONS[r["reason"]],
            r["level"],
            r["mean"],
            r["gap"],
            r["change"],
            r["high"],
            r["drop"],
            r["vol"],
            r["above"],
            r["eligible"],
            r["breadth"],
            r["cap"],
            z["trained"],
            z["through"],
            z["prediction"],
            z["naive"],
            z["end"],
            z["event"],
            z["forward"],
        ]


def export_accounts(study, spec):
    yield [
        "组合",
        "成本与资金",
        "仓位方案",
        "账户",
        "固定两年",
        "首个交易日",
        "结束日",
        "净收益",
        "年化",
        "期末权益_分",
        "开收盘最大回撤",
        "回撤高点",
        "回撤低点",
        "日线保守上界",
        "开收盘回撤合格",
        "两年翻倍且回撤合格",
        "现金翻倍且回撤合格",
        "上界口径达标",
        "首次尝试退出",
        "平均实际仓位",
        "约束周数",
        "费用合计_分",
        "委托数",
        "成交数",
    ]
    for key in spec["arms"]:
        for case in spec["scenarios"]:
            for mode, label in spec["modes"].items():
                account = study["result"][key][case][mode]
                for r in [account["full"], *account["trials"]]:
                    risk = r["risk"]
                    full = r["key"] == "full"
                    yield [
                        ARMS[key],
                        SCENARIOS[case],
                        label,
                        r["key"],
                        r["fixed"],
                        r["first"],
                        r["last"],
                        r["total"],
                        r["cagr"],
                        r["end_fen"],
                        risk["drawdown"],
                        " ".join(risk["peak"]),
                        " ".join(risk["trough"]),
                        risk["upper"],
                        risk["within"],
                        None if full else r["qualified"],
                        None if full else r["cash_goal"],
                        None if full else r["conservative"],
                        r["exit_day"],
                        r["average_weight"],
                        r["cap_weeks"],
                        r["cost_fen"],
                        r["orders"],
                        r["fills"],
                    ]


def export_orders(study, spec):
    yield [
        "组合",
        "执行情形",
        "方案",
        "信号日",
        "执行日",
        "状态",
        "账户风控上限",
        "方案目标仓位",
        "当日收盘实际仓位",
        "开盘成交前权益_分",
        "至下次执行开盘前或期末盈亏_分",
    ]
    for key in spec["arms"]:
        for case in spec["scenarios"]:
            for mode, label in spec["modes"].items():
                account = study["result"][key][case][mode]
                weekly = account["weekly"]
                after = [x["opening"] for x in weekly[1:]] + [account["full"]["end_fen"]]
                for r, w, end in zip(study["weeks"], weekly, after, strict=True):
                    yield [
                        ARMS[key],
                        SCENARIOS[case],
                        label,
                        r["signal"],
                        w["day"],
                        NAMES[r["state"]],
                        w["budget"],
                        w["target"],
                        w["actual"],
                        w["opening"],
                        end - w["opening"],
                    ]


def payload(study, spec, sample, audit):
    def trim(r):
        return {
            k: r[k]
            for k in (
                "key",
                "end_fen",
                "total",
                "qualified",
                "fixed",
                "exit_day",
                "cash_goal",
                "conservative",
            )
        } | {"dd": r["risk"]["drawdown"], "upper": r["risk"]["upper"]}

    slim = {}
    for key, cases in study["result"].items():
        slim[key] = {}
        for case, modes in cases.items():
            slim[key][case] = {}
            for mode, entry in modes.items():
                slim[key][case][mode] = {**entry, "trials": [trim(r) for r in entry["trials"]]}
    return {
        **study,
        "result": slim,
        "snapshot": sample,
        "names": NAMES,
        "reasons": REASONS,
        "events": event_summary(study["weeks"], study["diagnostic"]),
        "arms": ARMS,
        "cases": SCENARIOS,
        "modes": spec["modes"],
        "effects": activity(study),
        "audit": audit,
    }


def markdown(study, spec, view):
    sample = view["snapshot"]
    counts = view["audit"]
    source = (
        "本地收齐时间为 " + sample["received"]
        if sample["kind"] == "manual_week"
        else "一期归档行情只能用于回顾，无法确认当时是否在规定时间内收齐"
    )
    watch = view["watch"]
    coverage = ""
    if watch:
        state = "、".join(watch["reasons"]) or "满足周末时点要求"
        coverage = (
            f"最近一次输入核对在 {watch['session']}。核实 {watch['checked']} 只成分股和 {watch['rows']:,} 条日线，"
            f"{len(watch['short_history'])} 只上市历史未满 121 个交易日，不计入市场广度。{state}。[核对记录](regime_watch.json)"
        )
    lines = [
        "# 市场环境识别与仓位对照",
        "",
        "[交互看板](regime.html) · [周度指标](regime_weeks.csv) · [逐账户结果](regime_accounts.csv) · [每周实际仓位与盈亏](regime_positions.csv) · [研究规则](../regime/plan.json)",
        "",
        "**保留环境观察，暂不启用自动控仓。** 两种选股方法的三个执行情形中，加上环境上限后，八年年化收益均低于原策略。标准成本下，两种方法的 73 个两年起点均没有翻倍。目标仍为两年从 100 万元到 200 万元、回撤不超过 25%。",
        "",
        "## 单独的观察快照",
        "",
        f"最近收齐的完整周 {sample['signal']} 分类为 **{NAMES[sample['state']]}**。{REASONS[sample['reason']]}",
        f"沪深 300 收于 {sample['level']:.2f}，相对 120 日均值偏离 {pct(sample['gap'])}，近 20 个交易日涨跌 {pct(sample['change'])}，年化波动 {sample['vol']:.2%}。较近 60 个交易日高点回撤 {sample['drop']:.2%}。合资格的 {sample['eligible']} 只中有 {sample['above']} 只站上 60 日均线。",
        "",
        source
        + "。没有用该快照训练、筛选或回测，也没有生成交易指令。[供大模型解释的当周材料](regime_brief.md)只含当时的观察值与研究规则。",
        "",
        coverage,
        "",
        "## 开发历史对照",
        "",
        "2017 至 2024 年使用二期相同选股分数、现金起点、开收盘高点风控和撮合规则。每组都保留账户随回撤减仓的约束。原策略额外上限为 98%，环境组按周分类，固定组始终不高于 60%。实际仓位会受高点变化、整手、缓冲带、跳空和拒单影响。固定组的平均持股比例与环境组有差异。",
        "",
        "两年账户每月独立从现金开始，在周度收盘确认翻倍后从下一开盘尝试退出，按期末现金、持股和应收股息判断。相邻窗口重合 23 个月。八年账户不中途退出或重置高点。回撤按开盘成交前、扣费后与每日收盘统计，另用全部股票的日内极端价格构造保守上界。高低价可能发生在不同时刻。二期部分账户的五分钟核验没有混入这里的统一日线口径。",
    ]
    for key in spec["arms"]:
        lines += [
            "",
            f"### {ARMS[key]}",
            "",
            "| 执行 | 方案 | 八年年化 | 开收盘最大回撤 | 盘中保守上界 | 平均实际仓位 | 两年收益中位数 | 亏损起点 | 翻倍且回撤合格 | 固定四段达标 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in spec["scenarios"]:
            panel = study["result"][key][s]
            for mode, label in spec["modes"].items():
                row = panel[mode]
                f, a = row["full"], row["summary"]
                lines.append(
                    f"| {SCENARIOS[s]} | {label} | {pct(f['cagr'])} | {f['risk']['drawdown']:.2%} | {f['risk']['upper']:.2%} | {f['average_weight']:.2%} | {pct(a['median'])} | {a['losses']}/73 | {len(a['hits'])}/73 | {a['fixed_hits']}/4 |"
                )
        eff = view["effects"][key]["standard"]
        d = eff["pairs"]["off"]
        g = eff["sides"]
        lines.extend(
            [
                "",
                f"标准成本下，环境组有 {d['smaller_drop']} 个起点回撤更小，{d['better']} 个起点收益更高，{d['both']} 个两者同时改善。单个起点收益差的中位数为 {d['median_delta'] * 100:+.2f} 个百分点。",
                "",
                f"连续账户按原策略每段盈亏分组。亏损段环境组的盈亏差为 {g['negative']['diff'] / 1e6:+.2f} 万元，其余段为 {g['positive']['diff'] / 1e6:+.2f} 万元，合计 {d['extra_profit_fen'] / 1e6:+.2f} 万元。",
                "",
                "| 信号环境 | 跨越的调仓段 | 原策略净盈亏（万元） | 环境控仓净盈亏（万元） | 差额（万元） |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for k, gp in eff["states"].items():
            lines.append(
                f"| {NAMES[k]} | {gp['n']} | {gp['off'] / 1e6:+.2f} | {gp['on'] / 1e6:+.2f} | {gp['diff'] / 1e6:+.2f} |"
            )
        lines.extend(
            ["", "| 固定起点 | 原策略 | 环境控仓 | 固定六成上限 |", "|---|---:|---:|---:|"]
        )
        fixed = study["result"][key]["standard"]
        for i, t in enumerate(fixed["on"]["trials"]):
            if t["fixed"]:
                lines.append(
                    "| "
                    + t["key"]
                    + " | "
                    + " | ".join(pct(fixed[mode]["trials"][i]["total"]) for mode in spec["modes"])
                    + " |"
                )
    lines.extend(
        [
            "",
            "每段从执行日开盘成交前到下一执行日开盘成交前，末段止于最后收盘。两组本金路径、实际持股与手续费会逐渐不同，净盈亏差仅作账务拆解，不能单独归因为某个阈值。",
            "",
            "## 识别依据与小模型检验",
            "",
            spec["order"],
            "",
            "| 分类 | 周数 | 仓位上限（模拟） | 后续 20 日内曾下跌至少 5% | 第 20 日涨跌中位数 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, stats in view["events"].items():
        lines.append(
            f"| {NAMES[k]} | {stats['n']} | {spec['states'][k]['cap']:.0%} | {stats['events']}/{stats['matured']} | {pct(stats['median'])} |"
        )
    lines.extend(
        [
            "",
            "后续跌幅按沪深 300 价格指数相对信号收盘计算，未走满 20 日的周不评价。这些相互重叠的数据只描述历史。状态描述趋势与回撤，不能等同于未来上涨或下跌。",
            "",
            spec["probe_note"],
            "",
            "| 预测集合 | 事件数 / 总数 | 逻辑回归误差 | 历史频率误差 |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, label in [("all", "全部成熟预测"), ("disjoint", "按时间取互不重叠观察段")]:
        z = view["scores"][k]
        lines.append(
            f"| {label} | {z['events']}/{z['n']} | {z['model']:.4f} | {z['baseline']:.4f} |"
        )
    lines.extend(
        [
            "",
            "误差是预测概率与 0 或 1 结果之差的平方平均值，越低越好。两组比较均未显示小模型优于历史发生率。",
            "",
            "## 核验与范围",
            "",
            f"使用开发历史的 {counts['checked_states']} 个周信号，核对 {counts['accounts']:,} 个模拟账户、{counts['orders']:,} 笔委托。最大账差 {counts['max_difference_fen']} 分。原策略 444 个账户与二期复算一致。删去 {'、'.join(counts['truncations'])} 三个截点之后的数据重新拟合，截止当时的结果一致。",
            "",
            "同一批开发数据已被多次查看。没有新增独立样本，也没有以此次结果调参、连接券商或实盘。方法及来源见[三期说明](../regime/README.md)。",
            "",
        ]
    )
    return "\n".join(lines)


def render(study):
    spec = load(RULES)
    past = snapshot(spec)
    sample = most_recent_week(past)
    audit = {
        **portfolios(study, spec),
        **check_series(study, spec, past),
        "displayed": sample["signal"],
    }
    view = payload(study, spec, sample, audit)
    watch = latest()
    view["watch"] = watch
    extra = (
        {
            "regime_watch.json": json.dumps(watch, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        }
        if watch
        else {}
    )
    template = (HERE / "dashboard.html").read_text()
    checked(template.count("/*REGIME*/null") == 1, "missing data slot")
    js = json.dumps(view, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return {
        **extra,
        "regime.html": template.replace("/*REGIME*/null", js),
        "regime.md": markdown(study, spec, view),
        "regime_weeks.csv": sheet(export_weeks(study)),
        "regime_accounts.csv": sheet(export_accounts(study, spec)),
        "regime_positions.csv": sheet(export_orders(study, spec)),
        "regime_brief.md": note(sample),
        "regime_observation.json": json.dumps(sample, indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
    }, audit


def publish(study, verify=False):
    outputs, audit = render(study)
    if verify:
        report = load(RECEIPT)
        checked(
            report["result"] == sha(DATA)
            and report["audit"] == audit
            and set(report["outputs"]) == set(outputs),
            "changed report scope",
        )
        for name, s in outputs.items():
            path = REPORTS / name
            checked(
                sha(path) == report["outputs"][name] and path.read_bytes() == s.encode("utf-8"),
                f"regime output stale or modified: {name}",
            )
    else:
        for name, s in outputs.items():
            atomic(REPORTS / name, s)
        write_json(
            RECEIPT,
            {
                "result": sha(DATA),
                "outputs": {name: sha(REPORTS / name) for name in outputs},
                "audit": audit,
            },
        )
    print(
        f"已核验 {audit['checked_states']} 个周信号、{audit['accounts']:,} 个账户、{audit['orders']:,} 笔模拟委托，最大账差 {audit['max_difference_fen']} 分"
    )
