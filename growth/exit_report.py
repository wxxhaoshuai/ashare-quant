"""User-facing outputs for weekly goal-exit sensitivity. Never part of the primary rankings."""

import base64
import csv
import io
from statistics import median

import numpy as np

from growth import cashout, risk_report
from growth.analysis import paths
from growth.goals import profile
from reconcile import checked


def cases(study, plan):
    for bucket, specs in cashout.comparisons(plan).items():
        sources = study if bucket == "accounts" else study["cushion"]
        for spec in specs:
            key = spec["id"]
            result = study["goal_exit"]["results"][key]
            overlap = study["goal_exit"]["overlap"][key]
            yield bucket, spec, sources["results"][key], result, overlap


def table(study, plan, modes):
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(
        [
            "策略",
            "执行情形",
            "起始月份",
            "起点收盘日",
            "首个交易日",
            "期末交易日",
            "初始资金_元",
            "首次触及翻倍",
            "触发退出信号日",
            "信号日权益_元",
            "首次尝试卖出日",
            "首次空仓日",
            "退出卖单笔数",
            "拒绝笔数",
            "退出交易成本_元",
            "原期末权益_元",
            "尝试退出后期末权益_元",
            "触发后期末现金_元",
            "触发后期末持仓市值_元",
            "触发后期末应收_元",
            "期末剩余股票只数",
            "原净收益率",
            "尝试退出后净收益率",
            "原最大回撤",
            "尝试退出后最大回撤",
            "原两年达标",
            "尝试退出后两年达标",
            "入选四段固定窗口",
            "原连续回撤",
            "原连续账户回撤合格",
            "三种情形退出后同月都达标",
            "三种情形原连续回撤均合格",
        ]
    )

    def money(n):
        return "" if n is None else f"{n / 100:.2f}"

    def y(ok):
        return "是" if ok else "否"

    for _, spec, prior, after, overlap in cases(study, plan):
        for mode in plan["scenarios"]:
            ref = prior[mode]
            q = after[mode]
            for a, b in zip(ref["trials"], q["trials"], strict=True):
                key = a["key"]
                rec = q["details"].get(key, {})
                checked(key == b["key"] and (rec or a == b), "unexplained account change")
                w.writerow(
                    [
                        spec["name"],
                        modes[mode],
                        key,
                        a["anchor"],
                        a["first"],
                        a["last"],
                        money(a["start_fen"]),
                        a["touch"],
                        rec.get("signal"),
                        money(rec.get("prior_fen")),
                        rec.get("date"),
                        rec.get("flat"),
                        rec.get("sale_attempts", 0),
                        rec.get("sale_rejections", 0),
                        money(rec.get("exit_cost_fen", 0)),
                        money(a["end_fen"]),
                        money(b["end_fen"]),
                        money(rec.get("end_cash_fen")),
                        money(rec.get("end_market_fen")),
                        money(rec.get("end_pending_fen")),
                        rec.get("remaining"),
                        a["total"],
                        b["total"],
                        a["drawdown"],
                        b["drawdown"],
                        y(a["hit"]),
                        y(b["hit"]),
                        y(a["fixed"]),
                        ref["full"]["drawdown"],
                        y(ref["full"]["within"]),
                        y(key in overlap["common"]),
                        y(overlap["full_within"]),
                    ]
                )
    return "\ufeff" + s.getvalue()


def _pack(v):
    checked(min(v) > 0 and max(v) <= np.iinfo(np.uint32).max, "out-of-range exit curve")
    return base64.b64encode(np.asarray(v, dtype="<u4").tobytes()).decode("ascii")


def start_effect(q, observed):
    """Descriptive split at the second four years. This split is not used for selection."""
    rows = q["trials"]
    hits = set(observed["hits"])
    later = [r for r in rows if r["key"] >= "2021-01"]
    checked(
        len(later) == 25
        and rows[-1]["key"] == "2023-01"
        and hits.issubset({r["key"] for r in rows if r["hit"]}),
        "unexpected restart calendar",
    )
    success = [r for r in rows if r["key"] in hits]
    common = None
    if success:
        left = max(r["first"] for r in success)
        right = min(r["last"] for r in success)
        if left <= right:
            common = [left, right]
    return dict(
        first=min(hits) if hits else None,
        last=max(hits) if hits else None,
        intersection=common,
        n_later=len(later),
        later_hits=sum(r["key"] in hits for r in later),
        later_losses=sum(r["total"] < 0 for r in later),
        later_median=median(r["total"] for r in later),
    )


def unchanged(bucket, ref, q, risks, nav, dates):
    """Resurface every untriggered trial. Link to the primary NAV or store one supplemental path."""
    result = []
    records = {k: f for k, f in nav.groupby("trial", sort=False)} if bucket != "accounts" else {}
    for index, (x, y) in enumerate(zip(ref["trials"], q["trials"], strict=True), 1):
        k = x["key"]
        if k in q["details"]:
            continue
        checked(x == y, "untriggered path differs")
        start = dates.index(x["anchor"])
        encoded = None
        if bucket != "accounts":
            arr = records[k]
            values = [x["start_fen"], *arr.equity.to_list()]
            checked(
                arr.date.tolist() == dates[start + 1 : start + len(values)]
                and values[-1] == x["end_fen"],
                "incorrect supplemental path",
            )
            encoded = _pack(values)
        r = risks["marks"][k]
        result.append(
            dict(
                key=k,
                start=start,
                index=index,
                original=encoded,
                after=x["end_fen"],
                drawdown=x["drawdown"],
                open_dd=r["drawdown"],
                upper=r["upper"],
                hit=x["hit"],
                touch=x["touch"],
            )
        )
    checked(len(result) == q["unchanged"], "incorrect unchanged count")
    return result


def chart(folder, study, plan, dates):
    """All 73 starts per scenario. Store a second path only where the exit policy changed the ledger."""
    result = []
    for bucket, spec, prior, after, overlap in cases(study, plan):
        name = spec["id"]
        choices = {}
        for mode in plan["scenarios"]:
            ref = prior[mode]
            q = after[mode]
            picked = q["details"]
            events = []
            nav = paths(folder / bucket / name / mode) if picked or bucket != "accounts" else None
            if picked:
                slices = {k: f for k, f in nav.groupby("trial", sort=False) if k in picked}
                for x, y in zip(ref["trials"], q["trials"], strict=True):
                    k = x["key"]
                    if k not in picked:
                        continue
                    d = picked[k]
                    t = slices[k]
                    span = [x["anchor"], *t.date.to_list()]
                    a = [x["start_fen"], *t.equity.to_list()]
                    start = dates.index(x["anchor"])
                    first = span.index(d["date"])
                    b = a[:first] + d["daily"]
                    checked(
                        dates[start : start + len(span)] == span
                        and span[-1] == y["last"]
                        and span[first - 1] == d["signal"]
                        and a[first - 1] == d["prior_fen"]
                        and a[-1] == x["end_fen"]
                        and b[-1] == y["end_fen"]
                        and y["end_fen"]
                        == d["end_cash_fen"] + d["end_market_fen"] + d["end_pending_fen"],
                        "exit comparison is missing balances or dates",
                    )
                    for path, rec in [(a, x), (b, y)]:
                        check = profile(span, path, plan["goal"])
                        checked(all(check[col] == rec[col] for col in check), "incorrect exit chart")
                    fields = [
                        "signal",
                        "date",
                        "prior_fen",
                        "flat",
                        "sale_rejections",
                        "sale_attempts",
                        "exit_cost_fen",
                        "remaining",
                        "end_cash_fen",
                        "end_market_fen",
                        "end_pending_fen",
                    ]
                    events.append(
                        dict(
                            key=k,
                            start=start,
                            first=first,
                            original=_pack(a),
                            replacement=_pack(d["daily"]),
                            old_hit=x["hit"],
                            hit=y["hit"],
                            before=x["end_fen"],
                            after=y["end_fen"],
                            old_dd=x["drawdown"],
                            open_dd=d["risk"]["drawdown"],
                            upper=d["risk"]["upper"],
                            old_open_dd=study["open_risk"][name][mode]["marks"][k]["drawdown"],
                            drawdown=y["drawdown"],
                            **{col: d[col] for col in fields},
                        )
                    )
            checked(len(events) == q["triggered"], "incomplete comparison")
            risks = study["open_risk"][name][mode]
            choices[mode] = dict(
                baseline=ref["summary"]["hits"],
                risk=ref["full"]["drawdown"],
                fullOpen=risks["marks"]["full"],
                postOpen=risks["exit_test"],
                priorOpen=risks["primary"],
                summary=q["summary"],
                cash=q["closed_cash_wins"],
                below=q["ended_below"],
                gained=len(q["gained"]),
                lost=len(q["lost"]),
                events=events,
                unchanged=unchanged(bucket, ref, q, risks, nav, dates),
                periods=start_effect(q, risks["exit_test"]),
                distinct=q["distinct"],
                fixed=[
                    dict(
                        key=r["key"],
                        total=r["total"],
                        drawdown=r["drawdown"],
                        hit=r["hit"],
                        open_dd=q["details"]
                        .get(r["key"], {})
                        .get("risk", risks["marks"][r["key"]])["drawdown"],
                    )
                    for r in q["trials"]
                    if r["fixed"]
                ],
            )
        result.append(
            dict(
                id=name,
                name=spec["name"],
                modes=choices,
                overlap=overlap,
                openOverlap=risk_report.summary(study, name),
            )
        )
    return result


def markdown(study, plan):
    def p(x):
        return f"{x:+.2%}".replace("-", "−")

    lines = [
        "## 周度确认翻倍后尝试退出",
        "",
        "这项补充在发现许多账户只在途中翻倍后增加。正常周度信号日收盘权益首次达到 200 万元后，下一交易日开盘才可尝试卖出。此后目标仓位保持为零，卖不掉的股票等到下次正常调仓再尝试。期间回撤从最初的 100 万元算起。退出发生之前的账目逐行与原账比对。",
        "",
        "本表沿用最初的收盘回撤口径，含开盘价的复核见下一节。前五个数字列使用标准成本。现金达标还要求触发退出、全部股票卖完、期末现金达到 200 万元且回撤合格。最后三列用相同起点比较三个执行情形。互不重叠数是共同达标月份中最多能选出多少段不重叠的完整两年，不等同于独立样本量。连续回撤沿用八年原策略，超过 25% 的方法仍淘汰。",
        "",
        "| 方法 | 原达标 | 触发退出 | 退出后达标 | 现金达标 | 固定四段达标 | 双倍成本达标 | 预留现金达标 | 同月均达标 | 互不重叠数 | 最差连续回撤 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    total, triggered = 0, 0
    for _, spec, prior, after, overlap in cases(study, plan):
        q = after["standard"]
        s = q["summary"]
        total += sum(len(v["trials"]) for v in after.values())
        triggered += sum(v["triggered"] for v in after.values())
        lines.append(
            f"| {spec['name']} | {prior['standard']['summary']['hits']} | {q['triggered']} | "
            f"{s['hits']} | {q['closed_cash_wins']} | {s['fixed_hits']}/4 | {after['double']['summary']['hits']} | "
            f"{after['prefunded']['summary']['hits']} | {len(overlap['common'])} | {len(overlap['distinct'])} | "
            f"{overlap['full_max_dd']:.2%} |"
        )
        if risk_report.summary(study, spec["id"])["open_ok"] and s["hits"]:
            fixed = [r for r in q["trials"] if r["fixed"]]
            items = "、".join(r["key"][:4] + " 年起 " + p(r["total"]) for r in fixed)
            common = "、".join(overlap["common"]) or "无"
            details.append(
                f"- {spec['name']}的两年收益中位数为 {p(s['median'])}，{s['loss_count']} 个窗口亏损。"
                f"四段分别为 {items}。三种情形共同达标的起点为 {common}。"
            )
    lines += [
        "",
        *details,
        "",
        f"合计检查 {total:,} 个策略、情形与起点组合，其中 {triggered} 个触发退出并重新逐笔模拟。其余沿用已核对的原始账本。"
        "周内一度翻倍后又回落、最后一日才翻倍、退出时跳空和交易费用都可能使这些列出现差异。"
        "双倍成本情形会从第一笔交易开始改变持仓与触发时间。[规则](../growth/goal_exit.json) · [全部对照明细](growth_goal_exit.csv)",
        "",
    ]
    return lines
