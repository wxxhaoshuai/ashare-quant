"""Older studies as context, never fed into the new account or its acceptance gate."""

from decimal import Decimal

import pandas as pd

from adapt import BOOKS, CAPITAL, LOOP, MODES, REPORTS, ROOT
from alpha.common import guard, read, sha
from p0 import ARCHIVE, R1
from p0lab import BOOKS as THIRD

NAME = "强势股集中 · 开收盘减仓"
COSTS = dict(zip(MODES, ("标准成本", "双倍成本", "只用已有现金"), strict=True))
PRIOR = (
    ("首轮组合", R1, "ledgers", 5),
    ("首轮单项", R1, "increment_ledgers", 41),
    ("第二轮", ARCHIVE, "books", 27),
    ("第三轮", THIRD, "books", 12),
)


def original():
    files = read(ROOT / "artifacts/growth/report.json")["files"]

    def load(name):
        path = REPORTS / ("growth_" + name + ".csv")
        guard(sha(path) == files[path.name], "二期明细与导出凭证不符")
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    a, b = load("goal_exit"), load("open_risk")
    a = a[a["策略"] == NAME]
    b = b[(b["策略"] == NAME) & (b["账户"] != "连续八年")]
    match = a.merge(
        b,
        left_on=["策略", "执行情形", "起始月份", "期末交易日", "起点收盘日"],
        right_on=["策略", "执行情形", "账户", "期末交易日", "起点收盘日"],
        validate="1:1",
    )
    guard(len(a) == len(b) == len(match) == 219, "二期记录数量不同")
    result = []
    for row in match.to_dict("records"):
        fen = Decimal(row["尝试退出后期末权益_元"]) * 100
        guard(
            fen == int(fen) and Decimal(row["初始资金_元"]) == 1_000_000,
            "二期金额精度错误",
        )
        dd = float(row["退出后含开盘回撤"])
        ok = row["退出后含开盘达标"] == "是"
        guard(ok == (fen >= 2 * CAPITAL and dd <= 0.25), "二期达标标记与金额不符")
        result.append(
            {
                "batch": "二期 · 集中10只",
                "arm": "peaks_leader",
                "name": NAME,
                "scenario": next(k for k, v in COSTS.items() if row["执行情形"] == v),
                "key": row["起始月份"],
                "first": row["首个交易日"],
                "last": row["期末交易日"],
                "end_fen": int(fen),
                "total": int(fen) / CAPITAL - 1,
                "open_dd": dd,
                "upper": float(row["退出后日线上界"]),
                "qualified": ok,
            }
        )
    return pd.DataFrame(result)


def context(book=None):
    older = original()
    raw = [older]
    recent = []
    for batch, parent, folder, count in PRIOR:
        ref = folder + "/summary.json"
        guard(
            sha(parent / ref) == read(parent / "complete.json")["files"][ref],
            "旧研究档案校验失败 " + batch,
        )
        z = pd.DataFrame(read(parent / ref)["windows"])
        z = z.loc[~z.arm.isin(["price", "avg4"])].copy()
        guard(
            z.arm.nunique() == count
            and len(z) == count * 13 * 3
            and z.start_fen.eq(CAPITAL).all(),
            "以往对照范围不同",
        )
        z["batch"] = batch
        raw.append(z[older.columns])
    v = pd.DataFrame((book or read(BOOKS / "summary.json"))["windows"])
    v["batch"] = "本轮 · 五种适应方法"
    latest = v.loc[v.arm.isin(LOOP), older.columns]
    raw.append(latest)
    for part in raw:
        for (batch, mode), g in part.groupby(["batch", "scenario"], sort=False):
            guard(
                mode in MODES
                and not g.duplicated(["key", "arm"]).any()
                and (
                    g.qualified == ((g.end_fen >= 2 * CAPITAL) & (g.open_dd <= 0.25))
                ).all(),
                "历史目标或去重校验失败",
            )
            win = g.loc[g.end_fen.idxmax()]
            same = g.loc[g.arm.eq(win.arm)]
            chosen = g.loc[g.qualified].sort_values("last")
            apart = 0
            end = ""
            for item in chosen.itertuples():
                if item.first > end:
                    end = item.last
                    apart += 1
            recent.append(
                {
                    "batch": batch,
                    "scenario": mode,
                    "arms": g.arm.nunique(),
                    "n": len(g),
                    "starts": g.key.nunique(),
                    "hits": int(g.qualified.sum()),
                    "disjoint_hits": apart,
                    "winner": win["name"],
                    "key": win["key"],
                    "first": win["first"],
                    "last": win["last"],
                    "best_fen": int(win.end_fen),
                    "best_dd": float(win.open_dd),
                    "best_upper": float(win.upper),
                    "best_median": float(same.total.median()),
                    "best_losses": int(same.total.lt(0).sum()),
                }
            )
    combined = pd.concat(raw, ignore_index=True)
    return combined, pd.DataFrame(recent)
