"""One checked projection of the frozen P0 data to Chinese HTML, Markdown and CSV."""

import hashlib

import pandas as pd

from alpha.common import encode, guard, read, sha, write
from alpha.report import csv
from forward.clock_cn import shift
from p0 import (
    ARCHIVE,
    DATES,
    HERE,
    HOME,
    PROTOCOL,
    REPORTS,
    WATCH,
    bar_audit,
    precision,
    study,
)
from p0.freeze import INPUTS

EXPORTS = HOME / "exports.json"
PAGE = REPORTS / "p0.html"
MODES = ("standard", "double", "prefunded")
FAMILY = {
    "tape": "日线量价",
    "credit": "融资买入",
    "minutes": "五分钟",
    "resilience": "删日检验",
    "composite": "组合信号",
    "walk": "滚动学习",
}
FILES = {
    "summary": "27 项结论",
    "accounts": "168 个连续账户",
    "windows": "1,092 个两年账户",
    "annual": "分年损益",
    "stress": "去掉最强周",
    "attribution": "损益来源",
    "ranking": "两轮排序检验",
    "weekly": "信号周与到期收益",
    "return_tests": "周增量联合区间",
    "return_weeks": "逐周对数增量",
    "groups_year": "逐年排序",
    "groups_state": "分市场环境排序",
    "proximity": "相似因子",
    "coverage": "每周实际启用",
    "fits": "逐周训练记录",
    "minute_audit": "分时隔离原因",
    "watch": "300 只观察股票",
    "members": "8,100 个观察名次",
}
KEYS = [
    "arm",
    "sample",
    "scenario",
    "key",
    "first",
    "last",
    "start_fen",
    "end_fen",
    "net_fen",
    "cost_fen",
    "orders",
    "fills",
    "days",
    "total",
    "cagr",
    "bench",
    "vs_bench",
    "vs_price",
    "drawdown",
    "open_dd",
    "upper",
    "open_within",
    "upper_within",
    "average_weight",
    "max_stock",
    "max_industry",
    "turnover",
    "sharpe",
    "n",
    "hits",
    "disjoint_n",
    "disjoint",
    "doubled",
    "hit",
    "conservative_hits",
    "cash_hits",
    "conservative",
    "exit_day",
]


def _records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def _table(rows, mapping):
    result = []
    for row in rows:
        result.append(
            {
                "factor": mapping[row["arm"]],
                **{k: row[k] for k in KEYS if k in row},
                **{k + "_fen": v for k, v in row["costs"].items()},
            }
        )
    return result


def _counts(checks, accounts, windows, stress):
    lookup = {(r["factor"], r["sample"], r["scenario"]): r for r in accounts}
    guard(len(lookup) == len(accounts) == (len(checks) + 1) * 6, "连续账户组合数不匹配")
    by_period = {(r["factor"], r["sample"]): r for r in stress}
    guard(len(by_period) == len(stress) == 2 * len(checks), "去周诊断不完整")
    result = {}
    for m in MODES:
        for group, column in (("profitable", "net_fen"), ("ahead", "vs_price")):
            result[m + "_" + group] = [
                k for k in checks if all(lookup[k, e, m][column] > 0 for e in DATES)
            ]
    for col in ("after_drop", "edge_after_drop"):
        result[col] = [
            k for k in checks if all(by_period[k, e][col] > 0 for e in DATES)
        ]
    for col in ("positive_years", "winning_years"):
        result[col] = [k for k, item in checks.items() if item[col] >= 4]
    pool = [row for row in windows if row["factor"] != "price"]
    guard(
        len(pool) == len(checks) * 3 * 13
        and {row["sample"] for row in pool} == {"validation"}
        and len({(r["factor"], r["scenario"], r["key"]) for r in pool}) == len(pool),
        "滚动账户数、窗口或分段不匹配",
    )
    result["goals"] = {}
    for mode in MODES:
        part = [r for r in pool if r["scenario"] == mode]
        result["goals"][mode] = {
            "n": len(part),
            "doubled": sum(int(r["doubled"]) for r in part),
            "hit": sum(int(r["hit"]) for r in part),
            "peak_total": max(r["total"] for r in part),
        }
    return result


def _meta():
    files = (
        "publish.py",
        "dashboard.html",
        "style.css",
        "app.js",
        "precision.py",
        "bar_audit.py",
        "follow.py",
    )
    return {
        "code": {name: sha(HERE / name) for name in files},
        "protocol": sha(PROTOCOL),
        "run": sha(ARCHIVE / "complete.json"),
        "watch": sha(WATCH / "complete.json"),
        "features": sha(INPUTS / "complete.json"),
        "revision": sha(HOME.parent / "precision_review.json"),
        "generator": sha(HERE.parent / "alpha/report.py"),
    }


def _rows(d):
    r = []
    for key in d["order"]:
        check = d["checks"][key]
        row = {"factor": key, **d["catalog"][key], "arm": d["arms"][key]}
        row.update({k: v for k, v in check.items() if k not in ("periods", "issues")})
        for epoch in DATES:
            per = check["periods"][epoch]
            for k in ("weeks", "active", "used"):
                row[epoch + "_" + k] = per[k]
            for mode in MODES:
                record = next(
                    x
                    for x in d["accounts"]
                    if x["factor"] == key
                    and x["scenario"] == mode
                    and x["sample"] == epoch
                )
                for title in ("total", "vs_price", "open_dd", "upper"):
                    row[f"{epoch}_{mode}_{title}"] = record[title]
        row.update({"issues": encode(check["issues"]).decode()})
        r.append(row)
    return r


def collect():
    run = study.done()
    deps = _meta()
    locked = read(PROTOCOL)
    s = read(ARCHIVE / "summary.json")
    raw = read(ARCHIVE / "books/summary.json")
    watch = read(WATCH / "summary.json")
    sort = s["sort"]
    ids = s["arms"]
    order = s["order"]
    checks = s["returns"]["checks"]
    guard(
        len(order) == 27
        and set(ids) == set(order) == set(checks)
        and watch["order"] == order == locked["order"]
        and s["catalog"] == locked["catalog"]
        and not s["trade"]
        and not s["auto_promote"]
        and not watch["trade"],
        "观察与研究定义不一致",
    )
    inv = {"price": "price", **{v: k for k, v in ids.items()}}
    docs = {k: _table(raw[k], inv) for k in ("accounts", "windows")}
    for k in (
        "annual",
        "stress",
        "attribution",
        "weekly",
        "return_tests",
        "return_weeks",
    ):
        docs[k] = pd.read_parquet(ARCHIVE / (k + ".parquet"))
    for k in ("fits", "coverage"):
        docs[k] = pd.read_parquet(INPUTS / (k + ".parquet"))
    stocks = pd.read_parquet(WATCH / "stocks.parquet")
    members = pd.read_parquet(WATCH / "members.parquet")
    docs["watch"] = stocks
    docs["members"] = members.merge(
        stocks[["code", "name", "industry"]], on="code", how="left", validate="m:1"
    )
    docs["ranking"] = sort["totals"]
    docs["groups_state"] = sort["groups"]["state"]
    docs["groups_year"] = sort["groups"]["year"]
    docs["proximity"] = [
        {
            "epoch": e,
            "factor": k,
            "price": row["base"],
            **{"old_" + a: v for a, v in row["old"].items()},
        }
        for e in DATES
        for k, row in s["close"][e].items()
    ]
    docs["minute_audit"], bars = bar_audit.analyze()
    stress = _records(docs["stress"])
    counts = _counts(checks, docs["accounts"], docs["windows"], stress)
    meta = read(INPUTS / "summary.json")
    mini = {}
    for k in order:
        df = members.loc[members.factor == k].set_index("code").reindex(stocks.code)
        guard(
            len(df) == 300
            and df.notna().all(axis=None)
            and df.member_single.sum() == watch["items"][k]["selected"] == 20,
            "观察组不完整",
        )
        mini[k] = df[["used", "rank_single", "member_single", "score"]].values.tolist()
    guard(
        len(members) == 8100 and len(stocks) == 300 and stocks.code.is_unique,
        "观察记录不完整",
    )
    d = {
        "version": s["id"],
        "families": FAMILY,
        "files": FILES,
        "order": order,
        "catalog": s["catalog"],
        "arms": ids,
        "checks": checks,
        "passed": s["passed"],
        "counts": counts,
        "usage": s["usage"],
        "accounts": docs["accounts"],
        "nav": raw["nav"],
        "annual": _records(docs["annual"]),
        "stress": stress,
        "ranking": [t for t in sort["totals"] if t["factor"] in ids],
        "nonoverlap": sort["nonoverlap"],
        "close": s["close"],
        "calibration": sort["calibration"],
        "ledger": s["ledger"],
        "bars": bars,
        "market": _records(docs["minute_audit"]),
        "revision": precision.compare(),
        "funding": meta["funding"],
        "clock": {
            "locked": locked["locked"],
            "watch": read(WATCH / "complete.json")["created"],
            "done": run["created"],
            "entry": watch["entry"],
            "ends": [shift(watch["entry"], n) for n in (5, 20)],
        },
        "observation": watch,
        "stocks": _records(stocks),
        "ranks": mini,
        "proof": deps,
    }
    docs["summary"] = _rows(d)
    guard(set(docs) == set(FILES) and deps == _meta(), "报告文件或输入版本变化")
    return d, docs


def _percent(value):
    return "—" if value is None else f"{value:+.2%}".replace("-", "−")


def markdown(d):
    n = len(d["order"])
    counts = d["counts"]
    obs = d["observation"]
    check = d["checks"]
    led = d["ledger"]
    lookup = {(r["factor"], r["sample"], r["scenario"]): r for r in d["accounts"]}
    focus = d["bars"]["focus_2024"]
    guard(
        not d["passed"]["stable"]
        and counts["standard_ahead"] == ["b_quiet"]
        and sum(g["doubled"] for g in counts["goals"].values()) == 0,
        "本轮静态结论不适用于其他实验",
    )

    def totals(k, m):
        return " / ".join(_percent(lookup[k, e, m]["total"]) for e in DATES)

    quiet = next(
        row
        for row in d["stress"]
        if row["factor"] == "b_quiet" and row["sample"] == "validation"
    )
    out = [
        "# 第八阶段 · 资金行为与量价研究",
        "",
        "**没有一项新增信号达到稳定盈利的研究门槛。周一的模拟方案保持不变。**",
        "",
        f"{n} 项中有 {len(d['passed']['coverage'])} 项在两个时段的启用率都达到 80%。按标准费用，{len(counts['standard_profitable'])} 项在两段都盈利，只有「收强且融资不过热」两段都跑赢原价量。费用加倍后，它在前段亏损。标准费用下，去掉前段收益最高的一周，该段收益降至 {_percent(quiet['after_drop'])}。此例是查看历史结果后选取的说明，未据此调整交易规则。",
        "",
        "前段为 2022–2024 年，后段为 2025 年初至 2026 年 12 月 11 日。表内每格按前段 / 后段显示累计净收益，两个账户各从 100 万元独立起算。每项使用原价量排名 80% 与单一新信号排名 20%，比较基线只用原价量。缺失时回退，启用周不足也保留实际账户损益。",
        "",
        "| 信号 | 标准成本 | 双倍成本 | 预留现金 | 盈利年数¹ | 胜原价量年数¹ |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| 原价量 | " + " | ".join(totals("price", m) for m in MODES) + " | — | — |",
    ]
    for k in d["order"]:
        out.append(
            f"| {d['catalog'][k]['name']} | "
            + " | ".join(totals(k, m) for m in MODES)
            + f" | {check[k]['positive_years']} | {check[k]['winning_years']} |"
        )
    goals = counts["goals"]
    out.extend(
        [
            "",
            "¹ 按标准成本计算，2026 年仅到 12 月 11 日。预留现金只使用卖出前已有的现金买入。",
            "",
            "## 两年翻倍、回撤不超过 25%",
            "",
            f"剔除基线，每个情景有 {goals['standard']['n']} 个候选窗口。三种情景共 {sum(g['n'] for g in goals.values()):,} 个，期末无一翻倍。标准成本下最高累计净收益 {_percent(goals['standard']['peak_total'])}。每项各有 13 个互相重叠的月度起点，最多取 1 个互不重叠的窗口。近期未满两年。",
            "",
            "## 资金能否持续",
            "",
            f"12 月 25 日的 300 只成分股里，{obs['paired']} 只有完整的两侧数据，{obs['plain']} 只在四个五日段同时收强、融资买入占比超过完整窗口的全池中位数。每段轮流去掉一天，剩下 {obs['robust']} 只始终满足。新的融资因子使用至少滞后一天的买入额，不能识别资金所有人或算出机构净流入。",
            "",
            f"观察名单于 {d['clock']['watch']} 按本机时间封存。每项保留独立的 20 只静态观察组，以 {d['clock']['entry']} 开盘为起点。5 日和 20 日观察分别在 {d['clock']['ends'][0]}、{d['clock']['ends'][1]} 收盘并有合格快照后计算。报告只展示事前名单，无未来成绩。静态毛收益不代表成交收益。",
            "",
            "## 证据和边界",
            "",
            "- 2017–2021 年可用于模型预热。滚动拟合最多看 104 个合格周，只用严格早于信号日到期的结果，最少 24 周。两段评估历史此前均已用于研究，仍有选择偏差。",
            f"- 20 日排序登记 76 项，每段有 {d['calibration']['validation'][0]['effective']} 项满足区间计算条件。控制行业、原价量、成交额、动量、波动和换手。买卖端点受限的个股留空。5 日只看方向。周增量做 146 列联合检验，均按 8、13、26 周分块，每种重抽 5,000 次。这些校正不覆盖以往全部研究尝试。",
            "- 每段都要盈利、胜原价量、开收盘回撤及日内保守上界合格。另查预留现金、至少四个年份盈利及胜基线、分开剔除绝对与相对表现最强的周。删周按原收益路径去掉一个周回报，不重算持仓。",
            f"- 原件共 {d['bars']['rows']:,} 个分时股票日，其中 {d['bars']['rejected']:,} 个继续隔离。2024 年 {focus['weeks']} 个信号周均未达标，单看深市成交量偏差已令各周最高可能覆盖率不超过 {focus['max_coverage_ceiling_sz_volume']:.2%}。成因未定。",
            f"- 三项并列精度修订改变 {d['revision']['history']['ranks']:,} 个历史名次，观察名次及成员未变。原版保留备查，不能把两个版本当两次独立试验。",
            f"- 按已记录的交易重算 {led['accounts']:,} 本历史账、{led['days']:,} 个账户日，最大误差 {led['max_money_error_fen']} 分。只能证明内部一致，实际成交、数据历史修订和未来收益均未验证。",
            "",
            "[查看交互页面](p0.html)　[查看研究说明](../P0.md)　[查看上一轮](alpha.html)",
            "",
        ]
    )
    return "\n".join(out)


def page(d):
    template = (HERE / "dashboard.html").read_text(encoding="utf-8")
    values = {
        "/*STYLES*/": (HERE / "style.css").read_text(encoding="utf-8"),
        "/*APP*/": (HERE / "app.js").read_text(encoding="utf-8"),
        "/*DATA*/": encode(d)
        .decode()
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026"),
    }
    for k, v in values.items():
        guard(
            template.count(k) == 1 and "</script" not in v.lower(), "报告模板存在冲突"
        )
        template = template.replace(k, v)
    return template.encode()


def material():
    d, docs = collect()
    files = {"p0.html": page(d), "p0.md": markdown(d).encode()}
    for name, rows in docs.items():
        frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        for col in frame.select_dtypes(include="string"):
            frame[col] = frame[col].astype(object)
        files[f"p0_{name}.csv"] = csv(frame)
    guide = {
        "inputs": d["proof"],
        "exports": {n: hashlib.sha256(b).hexdigest() for n, b in files.items()},
    }
    return files, guide


def _check(files, actual):
    guard(EXPORTS.is_file() and read(EXPORTS) == actual, "发布清单缺失或研究依据变化")
    for n, b in files.items():
        path = REPORTS / n
        guard(
            path.is_file() and path.read_bytes() == b, "研究报告与重建内容不一致 " + n
        )
    return len(files)


def publish():
    files, proof = material()
    guard(proof["inputs"] == _meta(), "生成报告期间输入变化")
    for name, content in files.items():
        write(REPORTS / name, content)
    write(EXPORTS, proof)
    print("已核实", _check(files, proof), "份本机报告及数据表", PAGE)
    return PAGE


def verify():
    guard(EXPORTS.is_file(), "缺少 P0 导出清单")
    n = _check(*material())
    print("研究依赖、输入和封存档案核验通过，逐字节重建一致", n, "份")
    return n


if __name__ == "__main__":
    publish()
