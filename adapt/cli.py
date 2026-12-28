"""Local historical research only. No submission, account or service controls."""

import argparse
import json
import sys

import pandas as pd

from adapt import (
    ARMS,
    BOOKS,
    CHECK,
    EXPERTS,
    LOOP,
    PANEL,
    PRIMARY,
    STATES,
    assess,
    lock,
    observe,
)
from alpha.common import guard, read


def register(parser):
    subs = parser.add_subparsers(dest="action", required=True)
    for k, text in (
        ("status", "显示研究范围、历史结果和未决观察"),
        ("verify", "检查规则、数据、账目与显示文件完整性"),
        ("audit", "从原始封存数据重新逐笔核对，不重写账本"),
        ("report", "仅重建本地研究页、图表和下载文件"),
    ):
        subs.add_parser(k, help=text)
    show = subs.add_parser("inspect", help="查询特定周末的行情、风格权重和仓位上限")
    show.add_argument(
        "date", nargs="?", default="2026-12-25", help="已存信号日，YYYY-MM-DD"
    )
    show.add_argument("--arm", choices=ARMS, default=PRIMARY)
    follow = subs.add_parser("follow", help="只核对已到期和已归档行情对应的静态观察")
    follow.add_argument("--json", action="store_true")


def inspect(day, arm):
    lock.inputs()
    d = pd.read_parquet(PANEL / "decisions.parquet")
    found = d.loc[(d.signal == day) & (d.arm == arm)]
    guard(len(found) == 1, "该日期不在封存周末中。可查 2026-12-25 或历史执行周信号。")
    r = found.iloc[0]
    print(day, STATES[r.state], "·", ARMS[arm], "· 仓位上限", format(r.cap, ".0%"))
    print(
        f"距120日均线 {r.gap:+.2%} · 20日涨跌 {r.change:+.2%} · 60日线上 {r.breadth:.2%} · 距近高 {r['drop']:.2%}"
    )
    print("选股权重  " + "  ".join(f"{ARMS[k]} {r[k]:.2%}" for k in EXPERTS))
    if arm in ("pool", "conditional", "smart"):
        print(
            "到期周",
            r.available,
            "· 其中同类",
            r.matching,
            "· 最晚",
            r.train_end or "无",
            "·",
            ("已启用" if r.active else "等权预热"),
        )
    print(
        "模拟回放日 " + r.execute if r.execute else "本期只记录研究观察，未生成订单。"
    )


def status():
    assess.done()
    result = read(CHECK / "summary.json")
    print("区分行情 · 5 种方法 · 7 种对照 · 已经看过的历史，仅作模拟研究")
    for a in read(BOOKS / "summary.json")["accounts"]:
        if (
            a["arm"] in [*LOOP, "price", "combined", "equal", "pool"]
            and a["scenario"] == "standard"
        ):
            print(
                a["first"],
                a["last"],
                a["name"],
                f"累计 {a['total']:+.2%} · 含开盘回撤 {a['open_dd']:.2%} · 盘中保守上界 {a['upper']:.2%}",
                f" · 两年 {a['hits']}/73" if a["sample"] == "dev" else " · 未满两年",
            )
    print(
        f"通过稳定性 {len(result['stable'])}/5 · 同时通过固定两年目标 {len(result['target'])}/5 · 未调整原有模拟盘"
    )
    inspect("2026-12-25", PRIMARY)


def safe(args):
    try:
        if args.action == "status":
            status()
        elif args.action == "inspect":
            inspect(args.date, args.arm)
        elif args.action == "follow":
            data = observe.follow()
            if args.json:
                print(json.dumps(data, ensure_ascii=False, allow_nan=False))
            else:
                for r in data:
                    state = {
                        "pending": "等待到期",
                        "need_snapshot": "等待完整日线",
                        "observed": "已观察",
                        "insufficient": "覆盖不足",
                    }[r["status"]]
                    print(f"{r['horizon']} 个交易日 · {r['end']} 收盘后 · {state}")
                    if r["status"] in ("observed", "insufficient"):
                        print(f"全池有效 {r['used']}/300 · {r['method']}")
                        for k, v in r["baskets"].items():
                            label = (
                                "不足" if v["gross"] is None else f"{v['gross']:+.2%}"
                            )
                            print(ARMS[k], label, f"有效 {v['used']}/20")
        elif args.action in ("report", "verify", "audit"):
            from adapt import publish

            if args.action == "audit":
                lock.snapshot(verify=True)
                lock.ledgers(verify=True)
                assess.run(verify=True)
            if args.action == "report":
                print(publish.report())
            else:
                print("封存研究与展示复核通过", publish.verify(), "个文件 · 未操作账户")
        else:
            raise ValueError("未知操作")
        return 0
    except (
        FileNotFoundError,
        AssertionError,
        ValueError,
        KeyError,
        RuntimeError,
        OSError,
    ) as exc:
        print("复核中止 ·", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    register(parser)
    sys.exit(safe(parser.parse_args()))
