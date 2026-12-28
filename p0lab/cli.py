"""Inspect already-recorded accounts, verify their lineage, and read later outcomes."""

import argparse
import sys

from alpha.common import encode, read
from p0lab import BOOKS, MODES, panel

ACTIONS = {
    "status": "检查本地历史档案与稳定性门槛",
    "inspect": "按名称和版本对照两段净收益与回撤",
    "verify": "从封存资料重建并比对全部导出",
    "report": "重建交互看板和本地表格",
    "audit": "从原始资料复核评分、账户、统计和导出",
    "follow": "只读复核首期静态名单到期结果",
}
LABELS = {
    "pending": "未到期",
    "need_snapshot": "待日线归档",
    "insufficient": "行情覆盖不足",
    "observed": "已复核",
}
COSTS = dict(zip(MODES, ["标准", "双倍成本", "预留现金"], strict=True))


def register(parser):
    parser.description = "P0 第三轮 · 成本与选股对照，所有操作与模拟委托分离"
    parser.set_defaults(action="status")
    sub = parser.add_subparsers(dest="action", metavar="子命令")
    for action, help_text in ACTIONS.items():
        cmd = sub.add_parser(action, help=help_text, description=help_text)
        if action == "follow":
            cmd.add_argument(
                "--json", action="store_true", help="输出含缺失清单及金额差异的 JSON"
            )
        if action == "inspect":
            cmd.add_argument("name", choices=list(panel.names()))


def status():
    from p0lab import run

    seal = run.done()
    s = read(BOOKS / "summary.json")
    r = s["result"]
    print("第三轮 · 6 项因子各两版，另有两组对照。未接入交易。")
    print(
        seal["created"],
        s["ledger"]["accounts"],
        "本历史模拟账，金额最大误差",
        s["ledger"]["max_money_error_fen"],
        "分",
    )
    for k, text in [
        ("coverage", "覆盖充足"),
        ("rank", "排序检验"),
        ("account", "账户与覆盖"),
        ("increment", "收益增量"),
        ("extra", "附加稳定性"),
        ("stable", "全部通过"),
    ]:
        print(text, len(r["passed"][k]), "/ 12", *r["passed"][k])
    print(
        "两年翻倍",
        sum(v["doubled"] for v in r["goal"].values()),
        "/",
        sum(v["n"] for v in r["goal"].values()),
        "个候选情景窗口，含重叠",
    )


def show(name):
    from p0lab import run

    run.done()
    b = read(BOOKS / "books/summary.json")
    print(panel.names()[name], name, "· 两段独立账户，累计收益")
    if name in panel.catalog():
        print(panel.catalog()[name]["formula"])
    for row in b["accounts"]:
        if row["arm"] == name:
            print(
                row["first"],
                row["last"],
                COSTS[row["scenario"]],
                f"净收益 {row['total']:+.2%} 开收盘回撤 {row['open_dd']:.2%} 日内上界 {row['upper']:.2%} 成本 {row['cost_fen'] / 100:,.2f} 元",
            )


def follow(json_view):
    from p0lab.follow import follow as observe

    results = observe()
    if json_view:
        print(encode(results).decode())
        return
    for row in results:
        print(
            f"{row['horizon']} 个交易日 · {row['end']} 收盘后 · {LABELS[row['status']]}"
        )
        if row["used"] is not None:
            print("全池可比", row["used"], "/", row["eligible"])
            for k, v in row["baskets"].items():
                text = "—" if v["gross"] is None else f"{v['gross']:+.2%}"
                print(
                    panel.names()[k],
                    v["used"],
                    "/",
                    v["eligible"],
                    "静态毛收益",
                    text,
                    "" if v["active"] else "未启用，沿用对照",
                )


def safe(args):
    try:
        action = args.action or "status"
        if action == "status":
            status()
        elif action == "inspect":
            show(args.name)
        elif action == "follow":
            follow(args.json)
        else:
            from p0lab import publish, run

            if action == "audit":
                run.prepare(verify=True, deep=True)
                run.run(verify=True)
            if action == "report":
                publish.publish()
            elif action in ("audit", "verify"):
                publish.verify()
            else:
                raise ValueError("未知子命令")
        return 0
    except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
        print("研究复核未完成", str(exc) or repr(exc), file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser()
    register(parser)
    return safe(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
