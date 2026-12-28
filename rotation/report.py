"""Weekly ratings, actual historical weights, and controlled paired experiments."""

import json
from statistics import mean

from growth.design import load
from phase_reports import csv_text, html, publish
from reconcile import checked
from regime import RULES
from regime.analysis import ARMS, NAMES, SCENARIOS
from regime.forward import most_recent_week
from regime.review import compare
from regime.state import snapshot
from regime.study import read as regimes
from rotation import HERE, OUT, PLAN, intraday, trough
from rotation.monitor import observations
from rotation.review import audit

MODES = {"original": "原策略", "rotation": "加入轮动"}


def compose(study):
    spec = load(PLAN)
    observations_only = observations(spec)
    history = study["history"]
    obs = observations_only["series"]
    checks = audit(study, spec)
    statuses = {w["signal"]: NAMES[w["state"]] for w in regimes()["weeks"]}
    checked(list(statuses) == [w["signal"] for w in history], "unpaired market states")
    last = most_recent_week(snapshot(load(RULES)))
    if last["signal"] == obs[-1]["signal"]:
        statuses[last["signal"]] = NAMES[last["state"]]
    five = intraday.check(study)
    low = trough.check()
    data = {}
    for arm in spec["arms"]:
        data[arm] = {}
        for sc in spec["scenarios"]:
            pair = study["result"][arm][sc]
            rec = {"paired": compare(pair["rotation"], pair["original"])}
            for mode, book in pair.items():
                roll = [
                    {
                        **{
                            k: r[k]
                            for k in (
                                "key",
                                "fixed",
                                "total",
                                "qualified",
                                "conservative",
                                "cash_goal",
                                "exit_day",
                                "first",
                                "last",
                            )
                        },
                        "dd": r["risk"]["drawdown"],
                        "upper": r["risk"]["upper"],
                    }
                    for r in book["trials"]
                ]
                peak = (
                    five["results"].get(sc)
                    if five and arm == "peaks_leader" and mode == "rotation"
                    else None
                )
                rec[mode] = {
                    "full": book["full"],
                    "summary": book["summary"],
                    "trials": roll,
                    "path": book["path"],
                    "weekly": book["weekly"],
                    "leaders": mean(w["leaders"] / w["nav"] for w in book["weekly"]),
                    "refined": peak["upper"] if peak else None,
                }
            data[arm][sc] = rec
    return {
        "arms": {k: ARMS[k] for k in spec["arms"]},
        "scenarios": SCENARIOS,
        "modes": MODES,
        "history": history,
        "observations": obs,
        "blocked": observations_only["blocked"],
        "states": statuses,
        "dates": study["dates"],
        "benchmark": study["benchmark"],
        "audit": checks,
        "result": data,
        "trough": low,
        "plan": spec,
    }


def weeks_table(v):
    yield [
        "范围",
        "收盘日",
        "模拟调仓日",
        "行业快照",
        "环境",
        "可投股票",
        "参与排名股票",
        "行业",
        "行业样本",
        "排名",
        "前一周排名",
        "强度分",
        "近20日中位数",
        "此前40日中位数",
        "高于60日均线",
        "比例",
    ]
    for key, label in [("history", "开发历史"), ("observations", "仅观察")]:
        for w in v[key]:
            for r in w["rows"]:
                yield [
                    label,
                    w["signal"],
                    w["execute"],
                    w["industry_date"],
                    v["states"].get(w["signal"]),
                    w["eligible"],
                    w["covered"],
                    r["name"],
                    r["n"],
                    r["rank"],
                    r["previous"],
                    r["score"],
                    r["recent"],
                    r["earlier"],
                    r["above"],
                    r["breadth"],
                ]


def weights_table(v):
    yield [
        "策略",
        "成本情景",
        "方案",
        "信号日期",
        "执行日",
        "目标仓位",
        "执行日收盘净值元",
        "实际股票仓位",
        "排名前三含并列行业合计仓位",
        "行业",
        "行业市值元",
        "占净值",
    ]
    for arm in v["arms"]:
        for sc in v["scenarios"]:
            for mode, mode_name in MODES.items():
                weeks = v["result"][arm][sc][mode]["weekly"]
                for w, r in zip(v["history"], weeks, strict=True):
                    for name, fen in sorted(r["amounts"].items()) or [("未持仓", 0)]:
                        yield [
                            ARMS[arm],
                            SCENARIOS[sc],
                            mode_name,
                            w["signal"],
                            r["day"],
                            r["target"],
                            r["nav"] / 100,
                            r["market"] / r["nav"],
                            r["leaders"] / r["nav"],
                            name,
                            fen / 100,
                            fen / r["nav"],
                        ]


def accounts(study):
    yield [
        "策略",
        "成本情景",
        "方案",
        "起点",
        "固定起点",
        "首日",
        "末日",
        "期末元",
        "累计收益",
        "年化收益",
        "交易成本元",
        "收盘回撤",
        "开收盘回撤",
        "日线上界",
        "两年达标",
        "保守口径达标",
        "目标现金落袋",
        "目标退出日",
    ]
    for arm, by_scenario in study["result"].items():
        for sc, pair in by_scenario.items():
            for mode, panel in pair.items():
                for r in [panel["full"], *panel["trials"]]:
                    yield [
                        ARMS[arm],
                        SCENARIOS[sc],
                        MODES[mode],
                        r["key"],
                        r["fixed"],
                        r["first"],
                        r["last"],
                        r["end_fen"] / 100,
                        r["total"],
                        r["cagr"],
                        r["cost_fen"] / 100,
                        r["drawdown"],
                        r["risk"]["drawdown"],
                        r["risk"]["upper"],
                        *(
                            [
                                r["qualified"],
                                r["conservative"],
                                r["cash_goal"],
                                r["exit_day"],
                            ]
                            if r["key"] != "full"
                            else [None] * 4
                        ),
                    ]


def brief(w):
    lines = [
        (
            f"{w['signal']} 收盘 · 分类快照 {w['industry_date']} · {len(w['rows'])} 个行业 · "
            f"{w['covered']}/{w['eligible']} 只合格股票参加行业排名"
        )
    ]
    for r in w["rows"][:5]:
        lines.append(
            f"  {r['rank']}. {r['name']}　{r['score'] * 100:.1f} 分　近 20 日 {r['recent']:+.2%}　"
            f"{r['above']}/{r['n']} 只在 60 日均线上方"
        )
    return "\n".join(lines)


def md(v):
    latest = v["observations"][-1]
    p = v["result"]["peaks_leader"]["standard"]
    s = p["rotation"]["summary"]
    a = v["audit"]
    plan = v["plan"]
    lines = [
        "# 沪深 300 行业轮动研究",
        "",
        "**只保留为研究对照。** 强势股组合连续八年年化有所上升，两年达标次数减少。AI 价量组合在标准成本下收益和两年达标次数都下降。",
        "",
        "## 最近完整周",
        "",
        "~~~text",
        brief(latest),
        "~~~",
        "",
        (
            f"单独观察期覆盖 {v['observations'][0]['signal']} 至 {latest['signal']}，"
            "没有模拟下单或计算该段策略收益。行业得分表示相对强弱，无法直接证明资金流入或未来上涨。"
        ),
        "",
        "## 比较结果",
        "",
        (
            "每个账户从 100 万元现金出发。连续账户从 2017 年至 2024 年底。两年账户按月独立启动，"
            "周度检查翻倍后在下一次开盘尝试退出。只有期末净值至少 200 万元并且从高点算的开收盘最大回撤不超过 25% 才计为达标。"
        ),
        "",
        "| 策略 | 情景 | 方案 | 八年年化 | 开收盘回撤 | 日线保守上界 | 两年收益中位数 | 两年达标 | 固定起点达标 | 两年亏损 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in v["arms"]:
        for sc in v["scenarios"]:
            for mode, mode_name in MODES.items():
                z = v["result"][arm][sc][mode]
                m, t = z["full"], z["summary"]
                lines.append(
                    f"| {ARMS[arm]} | {SCENARIOS[sc]} | {mode_name} | {m['cagr']:.2%} | "
                    f"{m['risk']['drawdown']:.2%} | {m['risk']['upper']:.2%} | {t['median']:.2%} | "
                    f"{len(t['hits'])}/73 | {t['fixed_hits']}/4 | {t['losses']} |"
                )
    lines.extend(
        [
            "",
            (
                f"标准成本下，强势股加行业轮动的 {len(s['hits'])} 个达标起点全部位于 "
                f"{s['hits'][0]} 至 {s['hits'][-1]}，最多选出 {len(s['disjoint'])} 个互不重叠的达标窗口。"
                "73 个窗口相互重叠，不能把历史达标比例当作未来概率。"
            ),
            "",
            "## 回撤核验",
            "",
            (
                "开盘成交前、开盘扣费后和收盘可见的回撤给出下界。以所有持仓当日最高、最低同时发生计算保守上界。"
                "上界越线只能说明尚无法排除风险。"
            ),
        ]
    )
    if p["rotation"]["refined"]:
        lines.extend(
            [
                "",
                (
                    f"2021-02-18 的 10 只持仓按 48 个五分钟区间重新合计后，强势股轮动连续账户标准成本回撤范围为 "
                    f"{p['rotation']['full']['risk']['drawdown']:.3%} 至 {p['rotation']['refined']:.3%}。"
                    "仍无法排除盘中回撤超过 25%。只收窄风险区间，没有修改原账户和收益。"
                ),
            ]
        )
    if t := v["trough"]:
        lines.extend(
            [
                "",
                (
                    f"另核对 {'、'.join(t['days'])} 的 {t['pairs']} 个持仓日。"
                    f"{t['price_conflicts']} 组高低收与日线不符，{t['volume_conflicts']} 组成交量不符，未采用这些低点的分钟数据。"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## 方法及限制",
            "",
            plan["selection"],
            "",
            plan["stocks"],
            "",
            plan["evaluation"],
            "",
            (
                "每周最后一个交易日收盘计算，下一交易日开盘模拟交易。历史分类沿用项目季度快照，实际发布时间未逐条证明。"
                "沪深 300 覆盖有限，未入围的行业不会获得行业排名奖励。没有加入三期市场环境仓位开关或任何公告因子。"
                "基准为沪深 300 全收益指数。双倍成本同时放大佣金、过户费、印花税和冲击成本。"
            ),
            "",
            (
                f"逐项核对 {a['sectors']:,} 个行业周、{a['accounts']} 个账户、{a['orders']:,} 条委托，"
                f"最大账本差额 {a['max_difference_fen']} 分。三个时间截断点覆盖 {a['leave_one_out']} 次同行打分。"
                "结果来自已看过的开发历史，未证明未来有效。"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def reports(study, verify=False):
    view = compose(study)
    latest = {k: view[k] for k in ["blocked", "audit", "trough"]}
    latest.update(
        week=view["observations"][-1], simulation_only=True, broker_enabled=False
    )
    files = {
        "rotation.html": html(HERE, view),
        "rotation.md": md(view),
        "rotation_weeks.csv": csv_text(weeks_table(view)),
        "rotation_accounts.csv": csv_text(accounts(study)),
        "rotation_weights.csv": csv_text(weights_table(view)),
        "rotation_latest.json": json.dumps(
            latest, ensure_ascii=False, sort_keys=True, indent=2
        )
        + "\n",
    }
    publish(files, OUT / "reports.json", verify)
    return view
