"""Portable, deterministic R3 board. Never reads a live session or an external account."""

import hashlib

import pandas as pd

from alpha.common import encode, guard, read, sha, write
from alpha.report import csv
from alpha.shadow import DUE
from p0 import REPORTS
from p0lab import (
    BASE,
    BOOKS,
    DATES,
    HERE,
    HOME,
    MODES,
    PANEL,
    PROTOCOL,
    SLOW,
    panel,
    run,
)

INDEX = HOME / "exports.json"
PAGE = REPORTS / "p0lab.html"
CASES = [
    "y_lead",
    "y_excess",
    "y_entropy",
    "x_intraday_asym",
    "x_price_mass",
    "x_sector_hold",
]
LABELS = {
    "accounts": "连续账户",
    "differences": "盈亏差额",
    "annual": "分年归因",
    "stress": "剔除最佳周",
    "windows": "重叠两年",
    "ranking": "排序检验",
    "increments": "相对收益检验",
    "paths": "相对周收益",
    "coverage": "逐周覆盖",
    "members": "观察名单",
    "rules": "因子定义",
    "weekly": "周度排名统计",
    "checks": "门槛判定",
}


def provenance():
    return {
        "protocol": sha(PROTOCOL),
        "inputs": sha(PANEL / "complete.json"),
        "evaluation": sha(BOOKS / "complete.json"),
        "trade": False,
        "source": {
            k: sha(HERE / k)
            for k in (
                "publish.py",
                "view.html",
                "lab.css",
                "lab.js",
                "follow.py",
                "cli.py",
            )
        },
    }


def records(df):
    return df.astype(object).where(df.notna(), None).to_dict("records")


def columns(rows):
    return [
        {
            **{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
            **{c + "_fen": m for c, m in r["costs"].items()},
            **(
                {c: r["pnl"][c] for c in ["price_fen", "dividend_fen"]}
                if "pnl" in r
                else {}
            ),
        }
        for r in rows
    ]


def calibration(rank, result):
    out = {}
    for epoch in DATES:
        one = [j["effective"] for r in rank["seeds"] for j in r["calibration"][epoch]]
        two = [
            j["effective"]
            for r in result["calibration"][epoch]
            for j in r["calibration"]
        ]
        guard(
            len(one) == len(two) == 9 and len(set(one)) == len(set(two)) == 1,
            "分块可校正数不一致",
        )
        out[epoch] = {
            "rank": one[0],
            "account": two[0],
            "separate": rank["nonoverlap"][epoch]["count"],
        }
    return out


def material_data():
    finish = run.done()
    lock = read(PROTOCOL)
    summary = read(BOOKS / "summary.json")
    book = read(BOOKS / "books/summary.json")
    rank = summary["rank"]
    result = summary["result"]
    report = summary["score_audit"]
    checks = result["checks"]
    tables = {
        k: pd.read_parquet(BOOKS / (k + ".parquet"))
        for k in ("differences", "stress", "annual", "increments", "paths", "weekly")
    }
    for k in ("coverage", "members"):
        tables[k] = pd.read_parquet(PANEL / (k + ".parquet"))
    keys = panel.catalog()
    tables["accounts"] = pd.DataFrame(columns(book["accounts"]))
    tables["windows"] = pd.DataFrame(columns(book["windows"]))
    tables["rules"] = pd.DataFrame([{"factor": k, **v} for k, v in keys.items()])
    tables["ranking"] = pd.DataFrame(
        [{"seed": t["seed"], **v} for t in rank["seeds"] for v in t["totals"]]
    )
    tables["checks"] = pd.DataFrame(
        [
            {
                "factor": k,
                "name": summary["arms"][k],
                **{z: c[z] for z in result["passed"]},
                "reference": ref,
                **{
                    "vs_" + key: value
                    for key, value in note.items()
                    if key != "periods"
                },
                **{e + "_active": c["use"][e]["active"] for e in DATES},
                **{e + "_weeks": c["use"][e]["weeks"] for e in DATES},
            }
            for k, c in checks.items()
            for ref, note in c["references"].items()
        ]
    )
    data = tables["accounts"]
    windows = tables["windows"]
    delta = tables["differences"]
    terms = ["price_difference_fen", "dividend_difference_fen", "saved_fen"]
    guard(
        set(LABELS) == set(tables)
        and set(CASES) == set(panel.registry())
        and len(data) == 84
        and len(windows) == 546
        and len(delta) == 150
        and len(tables["checks"]) == 18
        and len(tables["ranking"]) == 3 * 4 * 88
        and len(tables["increments"]) == 3 * 2 * 196
        and len(tables["paths"]) == 253 * 50
        and len(tables["stress"]) == 50
        and len(tables["annual"]) == 14 * 3 * 5
        and len(tables["members"]) == 4200,
        "导出范围有异",
    )
    all_books = pd.concat([data, windows], ignore_index=True)
    guard(
        (data["price_fen"] + data["dividend_fen"] - data["cost_fen"])
        .eq(data["net_fen"])
        .all()
        and all_books[["impact_fen", "commission_fen", "transfer_fen", "stamp_fen"]]
        .sum(axis=1)
        .eq(all_books.cost_fen)
        .all()
        and delta[terms].sum(axis=1).eq(delta["net_difference_fen"]).all(),
        "归因未核平",
    )
    for row in data.itertuples():
        path = book["nav"][row.sample]["arms"][row.arm][row.scenario]
        guard(
            path[0] == 100_000_000
            and path[-1] == row.end_fen
            and row.end_fen - path[0] == row.net_fen,
            "净值重建不一致",
        )
    std = data[data.scenario == "standard"]
    lookup = std.set_index(["arm", "sample"], verify_integrity=True)
    both = [k for k in keys if all(lookup.loc[(k, e), "net_fen"] > 0 for e in DATES)]
    win = [
        k
        for k in keys
        if all(
            lookup.loc[(k, e), "net_fen"] > lookup.loc[(BASE, e), "net_fen"]
            for e in DATES
        )
    ]
    wins = [k for k in win if k in both]
    gain_count = sum(x["doubled"] for x in result["goal"].values())
    cases = sum(x["n"] for x in result["goal"].values())
    selected = tables["members"][tables["members"].member]
    guard(
        len(selected) == 280
        and gain_count == int(windows.loc[windows.arm.isin(keys), "doubled"].sum())
        and cases == 468,
        "模拟期数或名单错误",
    )
    # Interpretive example in the page is specific to the frozen release.
    guard(
        set(both) == {"x_price_mass", "y_excess", "y_lead"}
        and win == ["s_y_lead"]
        and not wins
        and not result["passed"]["stable"]
        and not gain_count
        and len(result["passed"]["coverage"]) == 10,
        "报告结论须与实际历史逐项核对",
    )
    subset = tables["ranking"]
    use = subset.loc[
        subset.factor.isin(keys)
        & subset.horizon.eq(20)
        & subset.seed.eq(lock["plan"]["rank_seeds"][0])
    ]
    inc = tables["increments"]
    inc = inc[inc.current & inc.seed.eq(lock["plan"]["account_seeds"][0])]
    guard(len(use) == 24 and len(inc) == 100, "说明区间样本遗漏")
    detail = {
        "proof": provenance(),
        "started": lock["locked"],
        "sealed": read(PANEL / "complete.json")["created"],
        "finished": finish["created"],
        "ledger": summary["ledger"],
        "catalog": keys,
        "count": {
            "both": both,
            "wins": wins,
            "win": win,
            "doubled": gain_count,
            "cases": cases,
            "unique": selected.code.nunique(),
            "checks": report["mixed_values"],
        },
        "cases": CASES,
        "order": [BASE, SLOW, *keys],
        "names": panel.names(),
        "modes": list(MODES),
        "dates": list(DATES),
        "checks": checks,
        "coverage": result["passed"]["coverage"],
        "goal": result["goal"],
        "watch": report["watch"],
        "targets": DUE,
        "nav": book["nav"],
        "account": records(data),
        "delta": records(delta),
        "stats": records(use),
        "intervals": records(inc),
        "stress": records(tables["stress"]),
        "calibration": calibration(rank, result),
        "rank_seeds": lock["plan"]["rank_seeds"],
        "account_seeds": lock["plan"]["account_seeds"],
        "tables": [
            {"name": label, "file": "p0lab_" + k + ".csv", "rows": len(tables[k])}
            for k, label in LABELS.items()
        ],
    }
    return detail, tables


def markdown(d):
    lines = [
        "# 资金与量价第三轮 · 交易成本对照",
        "",
        "[交互看板](p0lab.html) · [方法说明](../P0LAB.md) · [本地模拟对照](paper_compare.html)",
        "",
        "六个因子各有当期和四期两个版本。十个版本覆盖足够。标准成本下，三个版本在两段都盈利，一个版本在两段都胜原价量，没有版本同时满足这两个条件。没有版本通过稳定性检验。两段历史此前都用过。",
        "",
        "## 标准成本下的累计收益",
        "",
        "每段单独从 100 万元虚拟现金开始。后段截至 2026 年 12 月 11 日。对照及未启用的版本也列出。回撤取两段中较高的日内保守上界。",
        "",
        "| 方案 | 2022–2024 | 2025–2026 | 两段都盈利 | 两段都胜原价量 | 回撤上界 |",
        "| --- | ---: | ---: | --- | --- | ---: |",
    ]
    lookup = {
        (v["sample"], v["arm"]): v for v in d["account"] if v["scenario"] == "standard"
    }
    for k in d["order"]:
        a, b = (lookup[e, k] for e in DATES)
        tags = (
            ["—", "—"]
            if k in (BASE, SLOW) or not d["checks"][k]["coverage"]
            else [("是" if k in d["count"][z] else "否") for z in ("both", "win")]
        )
        name = d["names"][k] + (
            "（未启用）" if k in d["checks"] and not d["checks"][k]["coverage"] else ""
        )
        lines.append(
            f"| {name} | {a['total']:+.2%} | {b['total']:+.2%} | {tags[0]} | {tags[1]} | {max(a['upper'], b['upper']):.2%} |"
        )
    lines.extend(
        [
            "",
            "## 为什么把四期价量单独列出",
            "",
            "近期原价量、四期价量、加四期融资领先信号的累计收益依次为 +7.89%、+13.96%、+19.28%。相对四期价量，加入融资信号的增量为 53,211.65 元，包含价差变化 +49,796.53 元、股息变化 +5,265.97 元、成本多付 1,850.85 元。三项差值按两本实际模拟账核算，不能推断因果。",
            "",
            "同一候选在前段亏损 0.78%，双倍成本亏损 3.93%。作为解释例子，它是在看过结果后选出的。没有修改模拟策略。",
            "",
            "12 个版本 × 3 个情景 × 13 个重叠的两年窗口，期末翻倍 0 / 468。窗口来自前段，近期未满两年。每个版本的 13 个窗口中最多取一个互不重叠窗口。",
            "",
            "预先留存 14 组静态观察，每组 20 只，合计 59 只不同股票。按本地日历，5 和 20 日观察分别在 2027 年 1 月 5 日和 26 日收盘后核查。缺行情则等待可核验档案。",
            "",
            "## 本地数据表",
            "",
            *[f"- [{t['name']}]({t['file']}) · {t['rows']:,} 行" for t in d["tables"]],
            "",
            "金额字段以 _fen 结尾时单位为分，收益及回撤为小数。未定义的区间、相关系数和缺失项留空。",
            "",
        ]
    )
    return "\n".join(lines).encode()


def page(d):
    html = (HERE / "view.html").read_text(encoding="utf-8")
    for marker, body in (
        ("/*STYLE*/", (HERE / "lab.css").read_text(encoding="utf-8")),
        ("/*LOGIC*/", (HERE / "lab.js").read_text(encoding="utf-8")),
        (
            "/*DATA*/",
            encode(d)
            .decode()
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026"),
        ),
    ):
        guard(html.count(marker) == 1 and "</script" not in body.lower(), "模板冲突")
        html = html.replace(marker, body)
    return html.encode()


def material():
    d, tables = material_data()
    files = {"p0lab.md": markdown(d), "p0lab.html": page(d)}
    for k, table in tables.items():
        copy = table.copy()
        for c in copy.select_dtypes(include="string"):
            copy[c] = copy[c].astype(object)
        files["p0lab_" + k + ".csv"] = csv(copy)
    guard(len(files) == 15 and d["proof"] == provenance(), "发布期间依赖变化")
    proof = {
        "inputs": d["proof"],
        "exports": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }
    return files, proof


def match(files, proof):
    guard(read(INDEX) == proof, "报告清单或研究依据不符")
    for k, v in files.items():
        guard((REPORTS / k).read_bytes() == v, "报告与封存重建不同 " + k)
    print("已从本机归档重建并核实", len(files), "份看板、报告与数据表", PAGE)
    return len(files)


def publish():
    files, proof = material()
    for k, v in files.items():
        write(REPORTS / k, v)
    write(INDEX, proof)
    return match(files, proof)


def verify():
    guard(INDEX.is_file(), "第三轮缺少导出清单")
    return match(*material())
