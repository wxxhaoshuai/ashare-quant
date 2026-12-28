"""Command line for the frozen P0 experiment and isolated first-session checks."""

import argparse
import math
import re
import sys

ACTIONS = {
    "status": "核对封存档案并显示历史结论",
    "verify": "重建导出内容，逐字节核对",
    "run": "重放全部历史研究及观察名单，只核对已存在的封存结果",
    "audit": "从原始行情重算研究、账户和全部报告",
    "report": "重新生成本机图表及 CSV，不改封存结果",
    "inspect": "查看候选或股票的观察记录",
    "follow": "按到期日复查 5、20 日观察，不补位",
    "preflight": "复查 Mac、已运行服务和首日模拟状态",
}


def register(parser):
    parser.description = (
        "第八阶段 P0 · 仅研究及只读复查。任何命令都不会向外部账户提交委托。"
    )
    sub = parser.add_subparsers(dest="action", metavar="子命令")
    for key, label in ACTIONS.items():
        cmd = sub.add_parser(key, help=label, description=label)
        if key == "inspect":
            cmd.add_argument("target", help="候选标识或六位股票代码")
        if key == "follow":
            cmd.add_argument("target", nargs="?", help="可选候选标识")
            cmd.add_argument("--json", action="store_true", help="包含缺失名单和配对数")
        if key == "preflight":
            cmd.add_argument(
                "--quotes",
                action="store_true",
                help="额外只读请求两处公开行情，限首日开盘前，不入账",
            )
    from p0 import desk, reconcile

    desk.add_arguments(
        sub.add_parser("desk", help="生成首期模拟对照页或单组外部模拟成交核对页")
    )
    reconcile.add_arguments(
        sub.add_parser("reconcile", help="核对三个独立本地模拟计划或外部模拟交易记录")
    )


def _value(x, percent=False):
    if x is None or not math.isfinite(x):
        return "—"
    return f"{x:+.2%}" if percent else f"{x:+.5f}"


def inspect(target):
    import pandas as pd

    from alpha.common import guard, read
    from p0 import ARCHIVE, DATES, WATCH, study

    study.done()
    summary = read(ARCHIVE / "summary.json")
    key = target.strip().lower()
    meta = summary["catalog"].get(key)
    print("2026-12-25 研究截面 · 只读观察，不产生交易")
    if meta:
        print(key, meta["name"], "高值优先" if meta["direction"] > 0 else "低值优先")
        print(meta["formula"])
        test = summary["returns"]["checks"][key]
        records = read(ARCHIVE / "books/summary.json")["accounts"]
        for e, period in zip(DATES, ("2022–2024", "2025 至 2026-12-11"), strict=True):
            hit = test["periods"][e]
            table = {
                r["scenario"]: r
                for r in records
                if r["arm"] == summary["arms"][key] and r["sample"] == e
            }
            a = table["standard"]
            print(
                f"{period} · 启用 {hit['active']}/{hit['weeks']} 周 · 标准净收益 {a['total']:+.2%} · 相对原价量 {100 * a['vs_price']:+.2f} 个百分点 · 双倍成本 {table['double']['total']:+.2%} · 预留现金 {table['prefunded']['total']:+.2%}"
            )
            print(
                f"标准成本开收盘回撤 {a['open_dd']:.2%}，日内保守上界 {a['upper']:.2%}"
            )
        print(
            f"盈利 {test['positive_years']}/5 年 · 胜原价量 {test['winning_years']}/5 年 · 加强稳定性",
            "通过" if test["stable"] else "未通过",
        )
        info = read(WATCH / "summary.json")["items"][key]
        print(
            "静态观察", info["selected"], "只 · 与原价量重合", info["overlap"], "只。"
        )
        return
    guard(re.fullmatch(r"(?:s[hz]\.)?[0-9]{6}", key), "请输入有效因子标识或股票代码")
    stocks = pd.read_parquet(WATCH / "stocks.parquet")
    subset = stocks.loc[
        stocks.code.eq(key) if "." in key else stocks.code.str.endswith("." + key)
    ]
    guard(len(subset) == 1, "代码不在观察截面或指代不明确")
    z = subset.iloc[0]
    print(z.code, z["name"], z.industry, "· 融资数据日", z["_credit_last"] or "—")
    for name, plain, drop, day in (
        ("收盘强度", "pressure_raw", "r_pressure", "pressure_day"),
        ("融资占比", "margin_raw", "r_margin", "margin_day"),
    ):
        print(
            name,
            "最弱一段",
            _value(z[plain], plain == "margin_raw"),
            "删日下限",
            _value(z[drop], drop == "r_margin"),
            "对应日期",
            z[day] or "—",
        )
    print(
        "同时满足 · 完整段 / 删一天",
        ("是" if z.plain_pair else "否") + " / " + ("是" if z.strict_pair else "否")
        if z.eligible_pair
        else "缺数据",
    )
    print("融资买入和收盘强度无法识别机构净流入。")
    members = pd.read_parquet(WATCH / "members.parquet")
    g = members[members.code == z.code]
    print("原价量名次", z.rank_price, "· 以下为 27 个单项混合排名")
    for row in g.itertuples():
        print(
            row.factor,
            summary["catalog"][row.factor]["name"],
            row.rank_single,
            "观察组" if row.member_single else "组外",
            "" if row.used else "回退",
        )


def follow(target=None, as_json=False):
    from alpha.common import encode, guard
    from p0.follow import follow as observe

    data = observe()
    keys = list(data[0]["items"])
    if target is not None:
        guard(target in keys, "未知因子标识 " + target)
        keys = [target]
        for row in data:
            row["items"] = {target: row["items"][target]}
    if as_json:
        print(encode(data).decode())
        return
    print("静态观察 · 2026-12-28 开盘起算 · 不计成本，不代表可成交收益")
    names = {
        "observed": "已有达标的全池观察",
        "insufficient": "全池可观察比例不足",
        "pending": "尚未到期",
        "need_snapshot": "等待合格日线快照",
    }
    for row in data:
        print(f"{row['horizon']} 日 · {row['end']} 收盘后复查 · {names[row['status']]}")
        if row["status"] in ("pending", "need_snapshot"):
            continue
        print(f"全池 {row['used']}/{row['eligible']} 只")
        for k in keys:
            v = row["items"][k]
            print(
                k,
                f"可观察 {v['used']}/{v['eligible']} · 毛收益 {_value(v['gross'], True)} · 基准 {_value(v['base_gross'], True)} · 差 {_value(v['difference'], True)} · 排序相关 {_value(v['rank_ic'])}",
                v.get("reason") or "",
            )


def command(args):
    action = args.action or "status"
    if action == "desk":
        from p0 import desk

        return desk.run(args)
    if action == "reconcile":
        from p0 import reconcile

        return reconcile.run(args)
    if action == "preflight":
        from p0 import preflight

        return preflight.main(args.quotes)
    if action == "inspect":
        inspect(args.target)
    elif action == "follow":
        follow(args.target, args.json)
    else:
        from p0 import freeze, publish, study

        if action in ("run", "audit"):
            freeze.prepare(deep=action == "audit", verify=True)
            study.run(verify=True)
        if action in ("audit", "verify"):
            publish.verify()
        elif action == "report":
            publish.publish()
        if action in ("status", "audit", "run"):
            study.status()
            follow()
    return 0


def safe(args):
    try:
        return command(args)
    except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
        print("P0 核对未通过 ·", str(exc)[:400], file=sys.stderr)
        return 2


def main(argv=None):
    parser = argparse.ArgumentParser()
    register(parser)
    return safe(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
