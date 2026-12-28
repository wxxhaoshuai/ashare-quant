"""Deterministic, offline presentation of previously sealed accounts."""

from hashlib import sha256

import pandas as pd

from adapt import (
    ARMS,
    BOOKS,
    CHECK,
    EXPERTS,
    HERE,
    HOME,
    LOOP,
    MODES,
    PANEL,
    PLAN,
    PRIMARY,
    REPORTS,
    SAMPLES,
    STATES,
    assess,
    history,
)
from alpha.common import encode, guard, read, sha, write

MANIFEST = HOME / "exports.json"
FEES = history.COSTS
COUNTS = {
    "accounts": 72,
    "windows": 2628,
    "annual": 360,
    "regimes": 360,
    "episodes": 18288,
    "decisions": 6108,
    "watch": 240,
    "comparisons": 46,
    "draws": 828,
    "history": 4629,
    "batches": 18,
    "gates": 5,
}
DOWNLOADS = {
    "accounts": "连续账户",
    "windows": "两年起点",
    "annual": "逐年盈亏",
    "regimes": "分行情归因",
    "episodes": "逐次调仓与持有期",
    "decisions": "每周选股权重",
    "watch": "周末观察名单",
    "comparisons": "相对表现与删周",
    "draws": "分块检验",
    "history": "跨轮两年明细",
    "batches": "跨轮两年简表",
    "gates": "五项方法验收",
}
COLUMNS = [
    "sample",
    "arm",
    "name",
    "scenario",
    "key",
    "fixed",
    "first",
    "last",
    "days",
    "start_fen",
    "end_fen",
    "total",
    "cagr",
    "open_dd",
    "upper",
    "average_weight",
    "turnover",
    "cost_fen",
    "bench",
    "fills",
    "orders",
]
WINDOWS = [
    "key",
    "first",
    "last",
    "fixed",
    "end_fen",
    "total",
    "open_dd",
    "upper",
    "qualified",
    "cash_goal",
    "conservative",
    "bench",
    "cost_fen",
]
INTERVAL = [
    "execute",
    "until",
    "ending_mark",
    "net_fen",
    "net",
    "cost_fen",
    "requested",
    "fills",
    "budget",
    "exposure",
    "actual",
]
WEEK = [
    "signal",
    "sample",
    "original",
    "state",
    "gap",
    "change",
    "breadth",
    "drop",
    "vol",
    "available",
    "matching",
    "train_end",
    "active",
]


def tabulate(book, summary):
    c = pd.DataFrame(book["accounts"])[
        COLUMNS + ["hits", "disjoint", "cash_hits", "conservative_hits", "n"]
    ]
    w = pd.DataFrame(book["windows"])[
        COLUMNS
        + ["exit_day", "touch", "doubled", "qualified", "conservative", "cash_goal"]
    ]
    extra = {
        k: pd.read_parquet(CHECK / (k + ".parquet"))
        for k in ("annual", "regimes", "episodes", "comparisons", "draws")
    }
    decisions = pd.read_parquet(PANEL / "decisions.parquet")
    watch = pd.read_parquet(PANEL / "watch.parquet")
    watch = watch.loc[watch.member].sort_values(["arm", "rank"]).reset_index(drop=True)
    old, batches = history.context(book)
    data = {
        "accounts": c,
        "windows": w,
        **extra,
        "decisions": decisions,
        "watch": watch,
        "history": old,
        "batches": batches,
        "gates": pd.DataFrame([{"arm": k, **summary["gates"][k]} for k in LOOP]),
    }
    guard({k: len(v) for k, v in data.items()} == COUNTS, "报告覆盖范围变化")
    return data


def records(x):
    return x.to_dict("records")


def packed(book, result, frames):
    # Ship no program dependencies, market URL, account database or future labels.
    data = {
        "names": ARMS,
        "order": list(ARMS),
        "states": STATES,
        "stateKeys": list(STATES),
        "modes": FEES,
        "methods": list(LOOP),
        "experts": list(EXPERTS),
        "primary": PRIMARY,
        "rules": read(PLAN)["rules"],
        "summary": result,
        "downloads": DOWNLOADS,
        "lines": book["nav"],
        "blocks": {},
        "watchCount": frames["watch"].code.nunique(),
    }
    for k in ("accounts", "regimes", "annual", "comparisons", "batches"):
        data[k] = records(frames[k])
    d = frames["decisions"]
    d = d[d.arm.eq(PRIMARY)].reset_index(drop=True)
    guard(
        len(d) == d.signal.nunique() == 509
        and d.signal.is_monotonic_increasing
        and d.iloc[-1]["sample"] == "snapshot",
        "历史观察日历不完整",
    )
    data["calendar"] = records(d[WEEK])
    data["schemes"] = {}
    source = frames["decisions"]
    cash = frames["episodes"]
    cols = ["cap", *EXPERTS]
    data["intervalCols"] = INTERVAL
    for k in ARMS:
        live = source[source.arm.eq(k)].reset_index(drop=True)
        guard(d.signal.equals(live.signal), "调仓风格时间不同")
        data["schemes"][k] = live[cols].to_numpy(float).tolist()
        for mode in MODES:
            v = frames["windows"]
            trial = v[(v.arm == k) & (v.scenario == mode)].sort_values("key")
            g = cash[(cash.arm == k) & (cash.scenario == mode)].reset_index(drop=True)
            guard(
                len(trial) == 73
                and g.signal.equals(d.signal.iloc[:-1])
                and g.execute.equals(d.execute.iloc[:-1]),
                "区间与窗口日期错位",
            )
            data["blocks"][k + "_" + mode] = {
                "events": g[INTERVAL].values.tolist(),
                "goals": records(trial[WINDOWS]),
            }
    return data


def short_report(data, frames):
    acc = frames["accounts"]
    windows = data["summary"]["windows"]

    def get(k, s):
        return acc[
            (acc.arm == k) & (acc["sample"] == s) & (acc.scenario == "standard")
        ].iloc[0]

    rows = []
    for k in (
        "equal",
        "mix",
        "scale",
        "route",
        "pool",
        "conditional",
        "smart",
        "flat",
        "price",
        "combined",
        "leader",
        "defensive",
    ):
        a, b = (get(k, s) for s in SAMPLES)
        r = windows[k]["standard"]
        rows.append(
            f"| {ARMS[k]} | {a.cagr:.2%} | {a.open_dd:.2%} | {b.total:+.2%} | {b.open_dd:.2%} | {r['hits']} | {r['median']:+.2%} |"
        )
    top = max(
        [
            z
            for z in data["batches"]
            if z["scenario"] == "standard" and z["batch"].startswith("本轮")
        ],
        key=lambda r: r["best_fen"],
    )
    return "\n".join(
        [
            "# 行情变了，策略怎么跟",
            "",
            "[打开行情对照](adapt.html)　[逐周信号](adapt_decisions.csv)　[按行情查看](adapt_regimes.csv)　[两年明细](adapt_windows.csv)　[跨轮比较](adapt_batches.csv)　[复核说明](../ADAPT.md)",
            "",
            f"五种适应方法通过稳定性 {len(data['summary']['stable'])} 项，连同固定两年目标一起通过 {len(data['summary']['target'])} 项。当前仅作历史研究，保留周一三个虚拟账户原计划。",
            "",
            f"五种方法中标准费用下最好的单个两年起点来自「{top['winner']}」。{top['first']} 至 {top['last']}，100 万元变成 {top['best_fen'] / 1e6:.2f} 万元，含开盘回撤 {top['best_dd']:.2%}，日线保守上界 {top['best_upper']:.2%}。最好窗口是事后挑出的结果。",
            "",
            "## 同一组方法换个时段再看",
            "",
            "| 方法 | 2017–24 年化 | 前段回撤 | 近期累计 | 近期回撤 | 两年达标 / 73 | 两年收益中位数 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows,
            "",
            "两段分别从100万元起步。近期为2025年初至2026年12月11日，尚不足两年。收益含费用。回撤按开盘扣费前后与收盘权益计算，盘中风险另列保守上界。每月重启两年账户有73个起点，可取四段互不重叠。每个连续账户全程不重置高点。",
            "",
            "## 怎么理解",
            "",
            "1. 四种等权让量价、多因子、强势、低波的选股排名各占四分之一。只换风格会根据当周行情改四项占比。只调仓位保留等权，同时限制可用资金。两者一起用是事先指定的主方法。",
            "2. 学习版本使用此前已经到期的五日涨跌与评分的排名相关性，最多156周。同类样本少时会靠近全市场均值。评分权重不等于实际持仓比例。",
            "3. 本轮比较使用过往研究已经查看的历史。先登记后回放可以检查执行一致性，不能消除历史选择偏差。没有新增券商连接、自动委托或收益保证。",
            "",
        ]
    )


def build():
    assess.done()
    book = read(BOOKS / "summary.json")
    result = read(CHECK / "summary.json")
    frames = tabulate(book, result)
    data = packed(book, result, frames)
    page = (HERE / "view.html").read_text()
    for tag, content in (
        ("/*STYLE*/", (HERE / "style.css").read_text()),
        ("/*APP*/", (HERE / "app.js").read_text()),
        ("/*DATA*/null", encode(data).decode().replace("<", "\\u003c")),
    ):
        guard(page.count(tag) == 1, "模板缺少唯一占位符")
        page = page.replace(tag, content)
    files = {
        "adapt.html": page.encode(),
        "adapt.md": short_report(data, frames).encode(),
    }
    for k, df in frames.items():
        files["adapt_" + k + ".csv"] = df.to_csv(
            index=False, lineterminator="\n"
        ).encode("utf-8-sig")
    guard(len(files) == len(DOWNLOADS) + 2, "报告文件不全")
    return files


def version(files):
    return {
        "inputs": sha(CHECK / "complete.json"),
        "source": {
            name: sha(HERE / name)
            for name in (
                "publish.py",
                "history.py",
                "observe.py",
                "cli.py",
                "app.js",
                "view.html",
                "style.css",
            )
        },
        "files": {k: sha256(v).hexdigest() for k, v in files.items()},
    }


def verify():
    data = build()
    old = read(MANIFEST)
    guard(
        old == version(data)
        and all((REPORTS / k).read_bytes() == v for k, v in data.items()),
        "展示或归档发生变化，拒绝认证",
    )
    return len(data)


def report():
    files = build()
    for k, body in files.items():
        write(REPORTS / k, body)
    write(MANIFEST, version(files))
    verify()
    return REPORTS / "adapt.html"
