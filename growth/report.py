"""Publish the audited study locally as HTML, Markdown and machine-readable CSV."""

import base64
import csv
import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from growth import (
    CACHE,
    HERE,
    OUT,
    cushion,
    delivery,
    episode,
    exit_report,
    peaks,
    risk_report,
)
from growth.analysis import paths
from growth.design import RECORD, design, load
from growth.inputs import MANIFEST
from growth.study import INDEX
from ingest import ROOT, sha, write_json
from reconcile import checked

REPORTS = ROOT / "reports"
MODES = {"standard": "标准成本", "double": "双倍成本", "prefunded": "只用已有现金"}


def pct(v):
    return f"{v:+.2%}".replace("-", "−")


def points(v):
    return f"{v * 100:+.2f}".replace("-", "−") + " 个百分点"


def yuan(fen):
    return f"{fen / 100:,.2f}"


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def csv_sheet(study, plan, trial_only):
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(
        [
            "策略",
            "执行情形",
            "起点收盘日",
            "首个交易日",
            "期末交易日",
            "初始资金_元",
            "期末权益_元",
            "净收益率",
            "全收益指数涨跌幅",
            "年化收益率",
            "最大回撤",
            "回撤前高点",
            "回撤低点",
            "首次超过回撤上限",
            "首次触及翻倍",
            "期末翻倍",
            "本窗口同时达标",
            "属于四个固定起点",
            "连续账户回撤合格",
            "交易费用_元",
            "成交笔数",
            "申请笔数",
            "平均股票仓位",
            "组合双边成交额除二再除平均权益",
            "年化波动率",
            "夏普比率",
            "信息比率",
            "73个两年账户达标次数" if not trial_only else "连续账户最大回撤",
        ]
    )

    def flag(b):
        return "是" if b else "否"

    for spec in plan["strategies"]:
        for sname in plan["scenarios"]:
            q = study["results"][spec["id"]][sname]
            bench = study["benchmark"]
            for i, r in enumerate(q["trials"] if trial_only else [q["full"]]):
                b = bench["trials"][i] if trial_only else bench["full"]
                w.writerow(
                    [
                        spec["name"],
                        MODES[sname],
                        r["anchor"],
                        r["first"],
                        r["last"],
                        f"{r['start_fen'] / 100:.2f}",
                        f"{r['end_fen'] / 100:.2f}",
                        r["total"],
                        b["total"],
                        r["cagr"],
                        r["drawdown"],
                        r["peak"],
                        r["trough"],
                        r["breach"] or "",
                        r.get("touch") or "",
                        flag(r["doubled"]) if trial_only else "",
                        flag(r["hit"]) if trial_only else "",
                        flag(r["fixed"]) if trial_only else "",
                        flag(q["full"]["within"]),
                        f"{r['cost_fen'] / 100:.2f}",
                        r["fills"],
                        r["orders"],
                        r["average_weight"],
                        r["turnover"],
                        r["volatility"],
                        r["sharpe"],
                        r["information"],
                        q["full"]["drawdown"] if trial_only else q["summary"]["hits"],
                    ]
                )
    return "\ufeff" + s.getvalue()


def cushion_table(study, plan):
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(
        [
            "原策略",
            "减仓方案",
            "执行情形",
            "账户",
            "起点收盘日",
            "首个交易日",
            "期末交易日",
            "初始资金_元",
            "原期末权益_元",
            "减仓后期末权益_元",
            "原净收益率",
            "减仓后净收益率",
            "原最大回撤",
            "减仓后最大回撤",
            "减仓后回撤前高",
            "减仓后回撤低点",
            "减仓后首次超限",
            "原平均股票仓位",
            "减仓后平均股票仓位",
            "减仓后交易费用_元",
            "减仓后年化收益率",
            "原两年达标",
            "减仓后两年达标",
            "减仓后连续账户回撤合格",
            "属于四个固定起点",
            "减仓后首次触及翻倍",
            "减仓后期末翻倍",
            "减仓后受限调仓周数",
            "调仓周数",
        ]
    )
    names = {a["id"]: a["name"] for a in plan["strategies"]}
    for spec in [*cushion.arms(plan), *peaks.arms(plan)]:
        key = spec["id"]
        ref = key.split("_", 1)[1]
        for mode in plan["scenarios"]:
            src = study["results"][ref][mode]
            alt = study["cushion"]["results"][key][mode]
            for orig, new in zip(
                [src["full"], *src["trials"]], [alt["full"], *alt["trials"]], strict=True
            ):
                checked(
                    [orig[k] for k in ("key", "anchor", "first", "last", "start_fen")]
                    == [new[k] for k in ("key", "anchor", "first", "last", "start_fen")],
                    "different time periods",
                )
                full = orig["key"] == "full"
                w.writerow(
                    [
                        names[ref],
                        spec["name"],
                        MODES[mode],
                        "连续八年" if full else orig["key"],
                        new["anchor"],
                        new["first"],
                        new["last"],
                        f"{new['start_fen'] / 100:.2f}",
                        f"{orig['end_fen'] / 100:.2f}",
                        f"{new['end_fen'] / 100:.2f}",
                        orig["total"],
                        new["total"],
                        orig["drawdown"],
                        new["drawdown"],
                        new["peak"],
                        new["trough"],
                        new["breach"],
                        orig["average_weight"],
                        new["average_weight"],
                        f"{new['cost_fen'] / 100:.2f}",
                        new["cagr"],
                        "" if full else "是" if orig["hit"] else "否",
                        "" if full else "是" if new["hit"] else "否",
                        "是" if alt["full"]["within"] else "否",
                        "" if full else "是" if new["fixed"] else "否",
                        new.get("touch"),
                        "" if full else "是" if new["doubled"] else "否",
                        new["n_limited"],
                        new["weeks"],
                    ]
                )
    return "\ufeff" + s.getvalue()


def chart_payload(folder, study, plan, checks):
    """Pack daily equity as little-endian unsigned integer fen. No rounding to display precision."""
    schedule = study["schedule"]
    full = schedule[0]
    idx = pd.read_parquet(CACHE / "benchmarks.parquet").loc[full["anchor"] : full["last"], "H00300"]
    dates = idx.index.tolist()
    metadata = load(folder / "scoring.json")
    snap = load(MANIFEST)["summary"]
    results = {}
    for spec in plan["strategies"]:
        key = spec["id"]
        results[key] = {}
        for scenario in plan["scenarios"]:
            loc = folder / "accounts" / key / scenario
            q = study["results"][key][scenario]
            all_paths = paths(loc)
            rows = []
            for outcome, (trial, f) in zip(
                [q["full"], *q["trials"]], all_paths.groupby("trial", sort=False), strict=True
            ):
                checked(outcome["key"] == trial, "result and chart path disagree")
                start = dates.index(outcome["anchor"])
                end = dates.index(outcome["last"])
                checked(dates[start + 1 : end + 1] == f.date.to_list(), "wrong chart timeline")
                value = np.r_[outcome["start_fen"], f.equity.to_numpy()]
                checked(
                    0 < value.min()
                    and value.max() <= np.iinfo(np.uint32).max
                    and value[-1] == outcome["end_fen"],
                    "chart storage range exceeded",
                )
                fields = [
                    "end_fen",
                    "total",
                    "cagr",
                    "drawdown",
                    "within",
                    "touch",
                    "hit",
                    "doubled",
                    "peak",
                    "trough",
                    "cost_fen",
                    "average_weight",
                    "fills",
                    "orders",
                    "breach",
                    "max_gain",
                    "high_day",
                    "sharpe",
                    "max_stock",
                    "max_industry",
                    "mean_positions",
                    "turnover",
                    "gross_dividends",
                    "dividend_reserve",
                    "information",
                    "n_limited",
                    "weeks",
                ]
                rows.append(
                    {
                        **{n: outcome[n] for n in fields if n in outcome},
                        "start": start,
                        "openRisk": study["open_risk"][key][scenario]["marks"][trial],
                        "path": base64.b64encode(value.astype("<u4").tobytes()).decode("ascii"),
                    }
                )
            diag = {
                k: v for k, v in q["diagnostics"].items() if k not in ["lines", "yearly", "reasons"]
            }
            results[key][scenario] = dict(
                summary=q["summary"],
                rows=rows,
                diag=diag,
                opening=study["open_risk"][key][scenario]["primary"],
            )
    return dict(
        plan=plan,
        dates=dates,
        base=(idx * 100).round().astype(int).tolist(),
        schedule=schedule,
        results=results,
        benchmark=study["benchmark"],
        pairs=study["pairs"],
        ic=study["rank_ic"],
        robust=study["execution_robust"],
        overlap=study["overlap"],
        exit_diagnostic=exit_report.chart(folder, study, plan, dates),
        minute=risk_report.minute_summary(folder),
        budget=[
            dict(
                base=spec["id"].removeprefix("cushion_"),
                common=study["cushion"]["overlap"][spec["id"]]["common"],
                modes={
                    mode: dict(
                        summary=q["summary"],
                        full=q["full"],
                        zero=q["no_risk_weeks"],
                        risk=study["open_risk"][spec["id"]][mode]["marks"]["full"],
                        updated=study["cushion"]["results"][spec["id"].replace("cushion_", "peaks_")][
                            mode
                        ]["full"],
                        revised=study["open_risk"][spec["id"].replace("cushion_", "peaks_")][mode][
                            "marks"
                        ]["full"],
                    )
                    for mode, q in study["cushion"]["results"][spec["id"]].items()
                },
            )
            for spec in cushion.arms(plan)
        ],
        extra_checks=checks["cushion"],
        updated_checks=checks["peaks"],
        exit_stress={
            k: {x: v for x, v in item.items() if x != "changes"}
            for k, item in study["exit_stress"].items()
        },
        accounts=checks["accounts"],
        audit=checks["totals"],
        stamp=load(INDEX)["id"][:12],
        inputs=dict(
            weeks=metadata["weeks"],
            rows=metadata["rows"],
            fits=metadata["model_fits"],
            quotes=snap["values"]["rows"],
            events=snap["actions"]["reference_changes"],
            reviews=snap["actions"]["corrections"],
        ),
    )


def highlights(folder, study, checks):
    cases = study["open_risk"]
    primary = study["results"]
    safe = [k for k in primary if cases[k]["standard"]["marks"]["full"]["within"]]
    both = [k for k in safe if cases[k]["standard"]["primary"]["hits"]]
    principle = f"九组中有 {len(safe)} 组在连续八年的开盘和收盘估值下守住回撤上限。" + (
        f"其中 {len(both)} 组至少有一段两年账户达标。"
        if both
        else "其中没有一组在任何起点实现两年翻倍。"
    )
    key = "peaks_leader"
    probe = study["goal_exit"]["results"][key]
    standard = probe["standard"]
    ss = standard["summary"]
    by_mode = cases[key]
    stress = risk_report.summary(study, key)
    periods = exit_report.start_effect(standard, by_mode["standard"]["exit_test"])
    q = by_mode["standard"]
    hist = periods["intersection"]
    overlap = f"这些账户都覆盖 {hist[0]} 至 {hist[1]} 这段日历时间。" if hist else ""
    lines = [
        "## 结论与限制",
        "",
        f"- **标准成本下，{principle}** 原版纯价量和强势股集中组都曾在部分起点达标，"
        f"但连续账户含开盘回撤分别为 {cases['price']['standard']['marks']['full']['drawdown']:.2%} 和 "
        f"{cases['leader']['standard']['marks']['full']['drawdown']:.2%}，均超过 25%。",
        f"- 事后尝试让强势股组合按开收盘高点减仓，周收盘确认翻倍后从下次开盘退出。"
        f"含开盘达标次数从 {len(q['primary']['hits'])} 次增加到 {len(q['exit_test']['hits'])} 次，"
        f"其中 {standard['closed_cash_wins']} 次在模拟卖出、扣费后仍有至少 200 万元现金。"
        f"全部 73 段中有 {ss['loss_count']} 段亏损，两年收益中位数 {pct(ss['median'])}。",
        f"- 达标起点集中于 {periods['first']} 至 {periods['last']}。{overlap}"
        f"双倍成本与预留现金分别有 {len(by_mode['double']['exit_test']['hits'])} 和 "
        f"{len(by_mode['prefunded']['exit_test']['hits'])} 个达标起点，三种情形共同达标 {len(stress['common'])} 个，"
        f"其中最多只有 {len(stress['distinct'])} 段互不重叠。",
        f"- 事后单看 2021 年 1 月至 2023 年 1 月入场的 {periods['n_later']} 个完整账户，"
        f"{periods['later_hits']} 个达标、{periods['later_losses']} 个亏损，两年收益中位数 {pct(periods['later_median'])}。"
        "这组切分用来检查结果是否集中在特定时期，仍属于同一段历史。",
    ]
    minute = risk_report.minute_summary(folder)
    if minute:
        bound = minute["standard"]
        lines.append(
            f"- 强势股减仓版连续账户不设置翻倍退出。五分钟复核后的历史回撤估计为 "
            f"{bound['lower']:.3%} 至 {bound['upper']:.3%}，跨过 25% 上限。无法确认全程合格。"
        )
    replay = OUT / "reproduction.json"
    if replay.exists():
        audit = load(replay)
        groups = [checks, checks["cushion"], checks["peaks"]]
        books = sum(g["accounts"] for g in groups)
        orders = sum(g["totals"]["orders"] for g in groups)
        checked(
            audit["id"] == load(INDEX)["id"]
            and audit["matches"]
            and audit["accounts"] + audit["cushion_accounts"] + audit["peak_accounts"] == books,
            "unrelated replay receipt",
        )
        lines.append(
            f"- [隔离重训记录](../artifacts/growth/reproduction.json)覆盖 {audit['fits']} 次拟合、"
            f"{books:,} 本主试验和补充减仓账本，含 {orders:,} 笔模拟委托，最大账差 0 分。"
            "复现一致只能说明相同输入重新计算得到相同结果。"
        )
    lines.extend(
        [
            "",
            "[查看翻倍后退出对照](growth.html#exit/peaks_leader/standard/2019-01) · "
            "[查看同一策略的亏损起点](growth.html#exit/peaks_leader/standard/2021-10) · "
            "[逐账户核对风险](growth_open_risk.csv)",
            "",
        ]
    )
    return lines


def overlap_markdown(probe):
    group = probe["results"]["peaks_leader"]["standard"]
    n = len(group["hits"])
    w = group["interval"]
    checked(n > 1 and w["pairs"] == n * (n - 1) // 2, "missing overlap calculations")
    return [
        f"## {n} 个达标起点共享了多少行情",
        "",
        f"以标准成本下的强势股开收盘减仓版为例，保留周度确认翻倍后退出规则。"
        f"从最后一个达标账户起步至首个退出信号，所有达标账户都经历了 {w['first']} 至 {w['last']} 的 {w['sessions']} 个交易日。"
        f"这段时间内，账户净收益中位数为 {pct(w['gain'])}，沪深 300 全收益为 {pct(w['benchmark'])}。",
        "",
        f"- 逐户计算这段时间赚的钱占其两年净利润的比例，中位数为 **{w['share']:.2%}**。"
        f"用 {w['anchor']} 的收盘权益作为共同起点，空仓起步的账户使用初始现金。",
        f"- {n} 个账户共有 {w['pairs']} 对。每天按股票取两个账户中较低的权重，再逐股加总。"
        f"先取各日平均，再取所有配对的中位数，股票持仓重合度为 **{w['common_equity']:.2%}**，未把现金算进去。"
        f"同期每对账户日收益率的皮尔逊相关系数中位数为 {w['correlation']:.4f}。",
        "- 起点重叠，持仓也相近。此处先筛选达标结果，再描述它们的共同经历，不能用于预测。"
        "[逐账户净利润与各组重合情况](growth_overlap.json)涵盖 15 种方案和三种执行情形。各组的共同区间可能不同。",
        "",
    ]


def markdown(folder, study, checks, plan, probe):
    meta = load(folder / "scoring.json")
    prices = load(REPORTS / "growth_prices.json")
    fund_sources = "、".join(
        f"[{doc['day'][:4]} 年报]({doc['source']}#page={doc['pages'][0]})"
        for doc in prices["statements"]
    )
    snap = load(MANIFEST)["summary"]
    specs = plan["strategies"]
    results = study["results"]
    names = {a["id"]: a["name"] for a in specs}
    baseline = study["benchmark"]
    robust = "、".join(names[k] for k in study["execution_robust"]) or "无"
    rows = [results[s["id"]]["standard"] for s in specs]
    safe = [r for r in rows if r["full"]["within"]]
    local = sum(r["summary"]["hits"] > 0 for r in rows)
    lines = [
        "# 两年翻倍与回撤检验",
        "",
        "[交互看板](growth.html) · [所有两年账户](growth_windows.csv) · [连续账户](growth_continuous.csv) · [预先登记的规则](../growth/plan.json) · [复现与限制](../growth/README.md) · [回到一期](index.html)",
        "",
        f"**100 万元模拟现金，24 个月末权益至少 200 万元，最大回撤不超过 25%。** 折合年化复合收益 {(2**0.5 - 1):.2%}。期中越过 200 万元后回落不算达标。交易成本、股息税预留和拒单均进入账本。",
        "",
        f"按收盘统计，标准成本下 {len(specs)} 种方法中有 {local} 种至少在一个两年窗口同时达标，有 {len(safe)} 种的八年连续账户回撤不超过 25%。三个执行情形都在四段固定起点复现且连续回撤合格的方法为 **{robust}**。",
        "",
        "全部为已观察过的开发期历史。2025 年起的一期保留行情没有参与本轮训练、选股或收益测算。结果只描述历史模拟，不能当作未来达标概率。没有实盘候选或券商连接。",
        "",
        *highlights(folder, study, checks),
        *overlap_markdown(probe),
        "## 73 个入场月份分别从现金开始",
        "",
        "每月末新开一个独立模拟账户，等到正常周度信号后再交易，24 个月末按收盘持仓和现金、应收股息结算。表内收益为累计净收益。相邻窗口重叠约 23 个月，不能当成 73 次独立试验。",
        "",
        "| 方法 | 途中触及 | 期末翻倍 | 翻倍且回撤合格 | 亏损 | 两年最差 | 两年中位 | 两年最好 | 连续年化 | 连续最大回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, q in [(names[r["strategy"]], r) for r in rows] + [("沪深 300 全收益", baseline)]:
        s = q["summary"]
        t = {r["key"]: r for r in q["trials"]}
        b = q["full"]
        lines.append(
            f"| {name} | {s['months_touched']} | {s['finished']} | {s['hits']}/73 | "
            f"{s['loss_count']} | {pct(t[s['worst']]['total'])} | {pct(s['median'])} | "
            f"{pct(t[s['best']]['total'])} | {pct(b['cagr'])} | {b['drawdown']:.2%} |"
        )
    lines += [
        "",
        "## 四段不重叠起点与执行压力",
        "",
        "前四列分别列出标准成本下的两年净收益和最大回撤。最后一列按相同入场月份核对三种情形，只有该月全部达标才计入。连续账户单独计算回撤，越线就淘汰。四段均达标是本研究附加的跨时期比较标准。",
        "",
        "| 方法 | 2017–18 | 2019–20 | 2021–22 | 2023–24 | 标准 | 双倍成本 | 预留现金 | 同月均达标 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in specs:
        q = results[a["id"]]
        r = [f"{pct(x['total'])} / {x['drawdown']:.2%}" for x in q["standard"]["trials"] if x["fixed"]]
        n = [str(q[s]["summary"]["hits"]) for s in plan["scenarios"]]
        n.append(str(len(study["overlap"][a["id"]]["common"])))
        lines.append("| " + " | ".join([a["name"], *r, *n]) + " |")
    lines += ["", "## 哪些变化有用", ""]
    for pair in study["pairs"]["standard"]:
        lines.append(
            f"- 从{names[pair['left']]}改为{names[pair['right']]}，73 个相同起点中，"
            f"{pair['higher_return']} 个净收益更高，{pair['lower_risk']} 个回撤更低，"
            f"{pair['both']} 个两者都改善。逐窗口收益差中位数为 {points(pair['median_delta'])}，"
            f"回撤差中位数为 {points(pair['median_risk_delta'])}。"
        )
    lines += [
        "",
        "## 资金使用与收益集中度",
        "",
        "标准成本的八年连续账户。前五贡献占比按盈利股票合计金额计算，不用净利润作分母。选股相关性为每周打分与随后 20 个交易日收益的横截面秩相关均值，剔除尚未到期和端点不可交易的标签。只有核算日之前已实现的标签可以训练。",
        "",
        "| 方法 | 期末权益（元） | 交易成本（元） | 平均仓位 | 成交率 | 前五贡献占比 | 20 日秩相关 | 最大回撤区间 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for a in specs:
        q = results[a["id"]]["standard"]
        r, d = q["full"], q["diagnostics"]
        concentration = f"{d['top5_share']:.1%}" if d["top5_share"] is not None else "无"
        ic = study["rank_ic"]["gain"][a["signal"]]["mean"]
        lines.append(
            f"| {a['name']} | {yuan(r['end_fen'])} | {yuan(r['cost_fen'])} | {r['average_weight']:.1%} | "
            f"{r['fills'] / r['orders']:.1%} | {concentration} | {ic:+.4f} | {r['peak']} 至 {r['trough']} |"
        )
    lines += [
        "",
        "## 收益来源和不确定性",
        "",
        "同仓位对照按前一日股票市值占比配置沪深 300 全收益指数，其余持有现金，未收对照交易费。策略相对同仓位对照的差同时包含选股、交易和成本影响。最后一列以八周为一组，循环抽取 2,000 次，给出相对全仓指数的年化复合收益比的 2.5% 至 97.5% 分位范围。该范围仅作历史稳定性诊断，没有校正多次比较，不能解释成未来收益区间。",
        "",
        "| 方法 | 八年净收益 | 同仓位对照 | 相差 | 最差月份 | 当月收益 | 相对指数年化重采样范围 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in specs:
        q = results[a["id"]]["standard"]
        d = q["diagnostics"]
        lo, hi = d["excess_interval"]
        lines.append(
            f"| {a['name']} | {pct(q['full']['total'])} | {pct(d['matched_index'])} | "
            f"{points(d['vs_matched'])} | {d['worst_month']} | {pct(d['worst_month_return'])} | "
            f"{pct(lo)} 至 {pct(hi)} |"
        )
    lines += [
        "",
        "## 靠近 25% 时逐步减仓会怎样",
        "",
        "看过四组初步结果后增加这项诊断，只对原先目标仓位固定在 98% 的三种方法重算。保留原有免调仓区间、成交限制和选股规则。只改变目标仓位，持仓和实际成交也会随之改变。结果单列，不计入九组比较。[单独登记](../growth/cushion.json) · [逐账户比较](growth_cushion.csv)",
        "",
        "设收盘权益为 V，历史最高权益为 H。将 75% × H 作为参考线，超过该线的权益乘以 4，作为下次股票目标市值，最低为零，最高不超过 98% × V。回撤 10% 和 20% 时，目标仓位分别约为 66.7% 和 25%。接近上限后可能长期低仓位，跳空或卖不掉时仍可能越线。",
        "",
        "| 原策略 | 情形 | 原连续回撤 | 减仓后连续回撤 | 减仓后年化 | 平均仓位 | 两年收益中位 | 两年达标 | 不重叠达标 | 两年最深回撤 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    supplementary = study["cushion"]
    comments = []
    for spec in cushion.arms(plan):
        key = spec["id"]
        ref = key.removeprefix("cushion_")
        for mode in plan["scenarios"]:
            q = supplementary["results"][key][mode]
            orig = results[ref][mode]["full"]
            s = q["summary"]
            f = q["full"]
            lines.append(
                f"| {names[ref]} | {MODES[mode]} | {orig['drawdown']:.2%} | {f['drawdown']:.2%} | "
                f"{pct(f['cagr'])} | {f['average_weight']:.1%} | {pct(s['median'])} | {s['hits']}/73 | "
                f"{s['fixed_hits']}/4 | {s['worst_dd']:.2%} |"
            )
        comparison = supplementary["pairs"][key]["standard"]
        common = "、".join(supplementary["overlap"][key]["common"]) or "无"
        comments.append(
            f"- {names[ref]}减仓后，标准成本下收益更高且回撤更低的起点有 {comparison['both']} 个。三种情形都达标的起始月份为 {common}。"
        )
    lines += [
        "",
        *comments,
        "",
        f"补充诊断另核对 {checks['cushion']['accounts']} 本账、{checks['cushion']['totals']['orders']:,} 笔委托，最大账差 {checks['cushion']['totals']['max_difference_fen']} 分。"
        "仓位随历史高点变化的思路见[回撤管理研究](https://business.columbia.edu/sites/default/files-efs/pubfiles/6358/drawdownminimization.pdf#page=2)，"
        "定期调仓仍有[跳空风险](https://www.sciencedirect.com/science/article/pii/S0165188908000973)。4 倍系数来自本次 25% 上限的倒数，未尝试其他倍数。",
        "",
        *exit_report.markdown(study, plan),
        *risk_report.markdown(folder, study, checks, plan, MODES),
        "## 大额卖单对结果的影响",
        "",
        "补充诊断在发现雅戈尔反复拒单后增加，仅复放九个八年标准成本账户，不纳入原有达标统计。主试验按过去 20 日平均成交额的 0.2% 限制整笔成交。另按前收盘价估算涨停价，把卖单缩到上限内可申报的股数，剩余持仓等到下次正常调仓。不读取次日实际开盘价决定申报量。",
        "",
        "| 方法 | 原规则下卖单超额拒绝次数 | 最长连续拒绝周数 | 分批卖出后年化 | 年化变化 | 分批卖出后回撤 | 回撤变化 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in specs:
        diag = study["exit_stress"][a["id"]]
        rejected = diag["primary"]
        lines.append(
            f"| {a['name']} | {rejected['rejected']} | {rejected['longest']['weeks']} | "
            f"{pct(diag['cagr'])} | {points(diag['annual_change'])} | {diag['drawdown']:.2%} | "
            f"{points(diag['dd_change'])} |"
        )
    lines += [
        "",
        "## 账户和数据核对",
        "",
        f"- 独立核对华泰柏瑞沪深 300 ETF 的{fund_sources}。四个年末的持仓明细合计分别与行业汇总一致，"
        f"当时的 300 只成分股均在表内。共 {prices['unique_names']} 只不同股票、{prices['positions']:,} 项期末估值，"
        f"披露股数乘当日未复权收盘价与基金公允价值的最大差异为 {prices['max_difference_fen']} 分。"
        "基金持有额外股票，只凭这些持仓无法证明其他日期的名单、开盘价或成交量。[复核记录](growth_prices.json)",
        f"- {meta['weeks']} 个调仓周，{meta['rows']:,} 条候选记录，{meta['model_fits']} 次滚动拟合。每隔 4 个调仓周训练一次，每周更新分数。"
        "2017 年 2 月 17 日处于已知指数调整核对缺口，未发布新组合。",
        f"- 对齐 {snap['values']['codes']} 只历史股票的 {snap['values']['rows']:,} 条日线。核对 2017 至 2020 年共 {snap['actions']['early_changes']:,} 个前收盘参考价变动，"
        f"另核查 2021 年起补充退出行情的 {snap['actions']['exit_changes']:,} 处变动。"
        f"其中 {snap['actions']['corrections']} 个有额外来源记录，含 {snap['actions']['rights_not_subscribed']} 次未认购配股。[核对记录](../growth/corrections.json)",
        f"- 估值日线与行情逐条比对，收盘价差异 {snap['values']['close_differences']} 条、交易状态差异 {snap['values']['status_differences']} 条。"
        f"正常交易日缺少市净率 {snap['values']['missing']['pbMRQ']} 条，均为 002736 在 2014 年 12 月 29 至 31 日的记录，与滞后使用的训练及打分日期均未重合。"
        f"停牌或分母为零等情况仍会产生空值。正式打分中，账面市值比缺 {meta['missing_values']['bp']} 项、盈利收益率缺 {meta['missing_values']['ep']} 项、换手比缺 {meta['missing_values']['turn_ratio']} 项。"
        "模型保留空值，手工质量评分的缺失估值项不给分，不用后续值倒填。[输入核对](../data/growth/review.json)",
        f"- 复算 {checks['accounts']:,} 本账的 {checks['totals']['days']:,} 个账户交易日和 {checks['totals']['orders']:,} 笔委托，最大账差 {checks['totals']['max_difference_fen']} 分。"
        f"复现一期 {len(checks['control']['matched'])} 张表，在 3 个历史截点重训共 {len(checks['timing'])} 次，最大预测偏差 {max(r['max_error'] for r in checks['timing']):.3g}。",
        f"- 另从原始价格单独计算低波及强势分数，前后 {checks['independent_scores']['rows']:,} 份候选记录与 {checks['independent_accounts']} 本标准成本账户一致。",
        "- 采用当时已公布的沪深 300 成分及上一季行业。遇到停牌、涨跌停、资金或成交额约束会拒单。常规情形按开盘先卖后买近似，预留现金情形只能动用事先可用资金。收盘权益不含假设全部清仓的费用，日内最大跌幅也可能更大。",
        "- 估值滞后 20 个交易日。免费供应商的历史值缺少逐次修订时间，无法完全排除后见修订。配股不额外投入资金。股息税保守预留 20%，现金收益率设为零，未使用杠杆。",
        "- 20 日和 60 日模型都用下一交易日的调整后开盘价作为标签起点。标签用于排序训练，账户始终使用未复权价格和独立的分红记录。60 日路径含持有期收盘和端点开盘。所用信号及风控参数详见[登记配置](../growth/plan.json)。",
        "",
        "## 资料与复现",
        "",
        "沪深 300 价格与全收益指数来自[中证指数](https://www.csindex.com.cn/)。2018 年 6 月 18 日为[上交所公告的休市日](https://www.sse.com.cn/disclosure/announcement/general/c/c_20180606_4567900.shtml)，全收益指数图表中的当日零成交记录未计入。"
        "行情及换手估值字段参考[BaoStock 说明](https://baostock.com/mainContent?file=DailyUpdates.md)。"
        "盈利收益率的研究动机参考[中国市场规模与价值研究](https://www.nber.org/papers/w24458)，仓位控制参考[波动率管理研究](https://www.nber.org/papers/w22208)。两者都不能验证本次参数。",
        "",
        "历史检验只能提供假设情形下的表现。[投资者教育材料](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-47)也说明了历史回测的局限。",
        "",
        f"方案登记时间为 {datetime.fromisoformat(load(RECORD)['created']).strftime('%Y-%m-%d %H:%M:%S')}，上海时间。"
        f"本地试验编号为 `{folder.name}`。可用 `.venv/bin/python quant.py growth verify` 复核，用 `.venv/bin/python quant.py growth replay` 隔离重训。",
        "",
    ]
    return "\n".join(lines)


def publish(folder, study, checks):
    plan = design()
    data = chart_payload(folder, study, plan, checks)
    data["episodes"] = episode.calculate(folder, study, plan)
    template = (HERE / "dashboard.html").read_text(encoding="utf-8")
    if (ROOT / "artifacts/regime/completed.json").is_file() and (REPORTS / "regime.html").is_file():
        template = template.replace(
            "<!--REGIME_LINK-->", '<a id="regimeLink" href="regime.html">三期 · 市场环境识别 →</a>'
        )
    checked(template.count("/*EXITVIEW*/") == 1, "missing exit view slot")
    template = template.replace("/*EXITVIEW*/", (HERE / "exit_view.js").read_text(encoding="utf-8"))
    checked(template.count("/*GROWTH*/null") == 1, "missing payload slot")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    outputs = {
        "growth.html": template.replace("/*GROWTH*/null", blob),
        "growth.md": markdown(folder, study, checks, plan, data["episodes"]),
        "growth_overlap.json": json.dumps(
            data["episodes"], ensure_ascii=False, indent=2, allow_nan=False
        )
        + "\n",
        "growth_windows.csv": csv_sheet(study, plan, True),
        "growth_continuous.csv": csv_sheet(study, plan, False),
        "growth_cushion.csv": cushion_table(study, plan),
        "growth_goal_exit.csv": exit_report.table(study, plan, MODES),
        "growth_open_risk.csv": risk_report.table(study, plan, MODES),
    }
    review = delivery.verify(outputs, study)
    for target, content in outputs.items():
        atomic(REPORTS / target, content)
    write_json(
        OUT / "report.json",
        dict(id=load(INDEX)["id"], files={p: sha(REPORTS / p) for p in outputs}, review=review),
    )
    print("两年目标报告", REPORTS / "growth.html")
