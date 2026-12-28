"""Opening marks and conservative high/low envelopes, reported apart from closing results."""

import csv
import io

from growth import cashout, intraday, minutes
from growth.design import load
from ingest import sha
from reconcile import checked


def summary(study, key):
    modes = study["open_risk"][key]
    marks = [r["marks"]["full"] for r in modes.values()]
    common = sorted(set.intersection(*(set(r["exit_test"]["hits"]) for r in modes.values())))
    envelope = sorted(set.intersection(*(set(r["exit_test"]["envelope_hits"]) for r in modes.values())))
    checked(
        set(envelope) <= set(common) <= set(study["goal_exit"]["overlap"][key]["common"]),
        "inconsistent opening gate",
    )
    return dict(
        common=common,
        distinct=cashout.disjoint_starts(common),
        envelope=envelope,
        worst=max(r["drawdown"] for r in marks),
        upper=max(r["upper"] for r in marks),
        open_ok=all(r["within"] for r in marks),
        envelope_ok=all(r["upper_within"] for r in marks),
    )


def audit_1m(folder):
    if not intraday.REPORT.is_file():
        return None
    data = load(intraday.REPORT)
    checked(
        data["id"] == folder.name
        and data["five_minute_hash"] == sha(minutes.REPORT)
        and data["applied"] is False,
        "unverified cross-source check",
    )
    return data


def minute_summary(folder):
    if not minutes.REPORT.is_file():
        return None
    data = load(minutes.REPORT)
    checked(data["id"] == folder.name and data["strategy"] == minutes.KEY, "wrong minute study")
    check = audit_1m(folder)
    summary = {}
    for m, r in data["results"].items():
        summary[m] = {k: r[k] for k in ["lower", "upper", "result", "prior_upper"]}
        if check:
            summary[m]["one_minute"] = dict(
                different=check["high_diff"],
                bars=check["bars"],
                intervals=check["windows"][m]["possible_interval_end"],
            )
    return summary


def records(study, plan):
    for bucket, specs in cashout.comparisons(plan).items():
        source = study if bucket == "accounts" else study["cushion"]
        for a in specs:
            key = a["id"]
            yield a, source["results"][key], study["open_risk"][key], study["goal_exit"]["results"][key]


def table(study, plan, modes):
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(
        [
            "策略",
            "执行情形",
            "账户",
            "起点收盘日",
            "期末交易日",
            "收盘最大回撤",
            "含开盘最大回撤",
            "含开盘历史高点日期",
            "高点时刻",
            "高点权益_元",
            "含开盘回撤低点日期",
            "低点时刻",
            "低点权益_元",
            "含开盘首次越线日期",
            "首次越线时刻",
            "日线保守上界",
            "日线保守上界低点日",
            "原收盘达标",
            "原含开盘达标",
            "原即使按上界也达标",
            "退出后收盘回撤",
            "退出后含开盘回撤",
            "退出后日线上界",
            "退出后按收盘达标",
            "退出后含开盘达标",
            "退出后即使按上界也达标",
            "连续账户含开盘最大回撤",
            "连续账户日线保守上界",
        ]
    )

    def flag(test):
        return "是" if test else "否"

    for spec, bank, measures, cash in records(study, plan):
        for mode in plan["scenarios"]:
            q = bank[mode]
            risks = measures[mode]["marks"]
            full = risks["full"]
            alt = cash[mode]
            for i, r in enumerate([q["full"], *q["trials"]]):
                key = r["key"]
                info = risks[key]
                line = [
                    spec["name"],
                    modes[mode],
                    "连续八年" if i == 0 else key,
                    r["anchor"],
                    r["last"],
                    r["drawdown"],
                    info["drawdown"],
                    *info["peak"],
                    f"{info['high_fen'] / 100:.2f}",
                    *info["trough"],
                    f"{info['low_fen'] / 100:.2f}",
                    *(info["first_breach"] or ["", ""]),
                    info["upper"],
                    info["upper_date"],
                ]
                if not i:
                    line.extend([""] * 9)
                else:
                    other = alt["trials"][i - 1]
                    checked(other["key"] == key, "different risk date")
                    stress = alt["details"].get(key, {}).get("risk", info)
                    line.extend(
                        [
                            flag(r["hit"]),
                            flag(r["doubled"] and info["within"]),
                            flag(r["doubled"] and info["upper_within"]),
                            other["drawdown"],
                            stress["drawdown"],
                            stress["upper"],
                            flag(other["hit"]),
                            flag(other["doubled"] and stress["within"]),
                            flag(other["doubled"] and stress["upper_within"]),
                        ]
                    )
                w.writerow([*line, full["drawdown"], full["upper"]])
    return "\ufeff" + s.getvalue()


def markdown(folder, study, checks, plan, modes):
    lines = [
        "## 只看收盘会漏掉多大的回撤",
        "",
        "主试验的回撤按收盘计算。补充检查把每次开盘成交前、扣费后与收盘按顺序连接，高点不重置。若这条路径已越过 25%，即使只看收盘未超限，也不符合风险目标。开盘估值采用各股当日开盘价，停牌延续估值。不同股票开盘时间可能不完全同步。",
        "",
        "按当日持仓把各股最高价合计作为当天权益的上界，最低价合计作为下界，再计入开盘前资产和初始本金，得到偏保守的回撤上界。极值未必同时出现。上界超过 25% 只能说明日线无法排除越线，不能断言实际跌到了上界。所有估计均依赖模拟成交、费用和价格数据。",
        "",
        "发现按收盘高点减仓仍会在开盘越线后，对同三组增加[开收盘减仓](../growth/peaks.json)。计算仓位时，将过去的开盘前权益也记入历史峰值。当天订单仍由前收盘冻结。"
        f"新版本单独复核 {checks['peaks']['accounts']} 个账户、{checks['peaks']['totals']['orders']:,} 笔委托，最大账差 {checks['peaks']['totals']['max_difference_fen']} 分。收益和回撤可能同时改变。",
        "",
        "前三列风险数值和两年达标次数均用标准成本，含开盘达标要求两年末权益达到 200 万元且开收盘回撤不超 25%。后三列比较所有执行情形。退出统计仅用于两年账户，连续账户始终沿用未退出规则。[逐账户回撤](growth_open_risk.csv)",
        "",
        "| 方法 | 连续收盘回撤 | 含开盘回撤 | 日线保守上界 | 含开盘达标 | 退出后含开盘达标 | 退出后三种情形同月达标 | 最多不重叠段数 | 最差连续含开盘回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spec, bank, measures, _ in records(study, plan):
        key = spec["id"]
        q = measures["standard"]
        base = bank["standard"]["full"]
        full = q["marks"]["full"]
        same = summary(study, key)
        lines.append(
            f"| {spec['name']} | {base['drawdown']:.2%} | {full['drawdown']:.2%} | {full['upper']:.3%} | "
            f"{len(q['primary']['hits'])}/73 | {len(q['exit_test']['hits'])}/73 | {len(same['common'])}/73 | "
            f"{len(same['distinct'])} | {same['worst']:.2%} |"
        )
    lines.append("")
    minute = minute_summary(folder)
    if minute:
        lines.extend(
            [
                "### 对 2021 年 2 月 18 日进一步查证",
                "",
                "强势股开收盘减仓版的三本连续账户中，按日线高低价上下界筛查，只有这个交易日可能形成导致回撤越线的前高。另取当天持仓涉及的 10 只股票共 480 条 5 分钟行情，核对收盘与当日高低价。保留开盘集合竞价和当日费用，按五分钟窗口分别合计各股收盘、最高和最低估值。其余日期仍用日线。"
                "区间左端为加入当天五分钟估值后的模拟最大回撤，右端为缩小后的保守上界。该复核不改变原账户。[五分钟核验记录](growth_minutes.json)",
                "",
            ]
        )
        for mode in plan["scenarios"]:
            x = minute[mode]
            lines.append(f"- {modes[mode]}下为 {x['lower']:.3%} 至 {x['upper']:.3%}，{x['result']}。")
        lines.append("")
        probe = audit_1m(folder)
        if probe:
            row = probe["windows"]["standard"]
            checked(
                all(r["possible_interval_end"] == ["09:35"] for r in probe["windows"].values()),
                "new unresolved time",
            )
            lines += [
                "三种情形的不确定性都集中在 09:30 到 09:35 这一段。按标准成本，"
                f"即便只看之后开收盘实际记录的最低权益 {row['low_observed_fen'] / 100:,.2f} 元"
                f"（{row['low_observed_day']}），当时峰值只要达到 {row['sufficient_peak_fen'] / 100:,.2f} 元就会越线。"
                f"当天五分钟收盘与开盘观测的最高权益为 {row['observed_peak_fen'] / 100:,.2f} 元，"
                f"按同一时段各股最高价求和的上界为 {row['peak_bound_fen'] / 100:,.2f} 元，分列门槛两侧。",
                "",
                f"另核对[公开的一分钟数据]({probe['source']})共 {probe['bars']:,} 条。"
                f"日开盘价、收盘价和全天成交量吻合，但 {probe['high_diff']} 只股票当日最高价有差异。"
                f"按相同五分钟时段汇总，首段有 {probe['first_high_diff']} 只的最高价不同，"
                f"全日共 {probe['close_diff']} 处收盘价差异、{probe['volume_diff']} 处成交量差异。"
                "尚无法确定是时间边界、取样方式或其他来源差异，未用它缩小风险范围。"
                "[一分钟来源核对与峰值门槛](growth_intraday.json)",
                "",
            ]
    return lines
