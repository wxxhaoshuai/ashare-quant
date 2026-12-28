"""One locked signal, two horizons, no written orders or replacement constituents."""

from math import ceil

import numpy as np
import pandas as pd

from alpha import extra_watch, safeguard, shadow
from alpha.common import guard, read
from p0.follow import _snapshot
from p0lab import BASE, KEYS, PANEL, SLOW, panel, run, statistics

METHOD = (
    "静态名单，入场开盘至到期开盘的等权复权毛收益。全池至少240只，各组至少16只。"
    "停牌、方向受限或无行情的股票不补位，仅对可观察股票求均值。未启用时不报告增量。"
    "未计费，不代表实际成交。"
)


def locked():
    run.sources()
    frame = pd.read_parquet(PANEL / "features.parquet")
    frame = frame.loc[frame.epoch.eq("watch")].reset_index(drop=True)
    cases = read(PANEL / "check.json")["watch"]
    members = pd.read_parquet(PANEL / "members.parquet")
    guard(
        len(frame) == frame.code.nunique() == 300
        and frame.signal.eq(safeguard.SIGNAL).all()
        and frame.execute.eq(safeguard.SESSION).all()
        and set(members.arm) == set(cases) == set(panel.names())
        and len(members) == 4200,
        "未按计划封存观察",
    )
    groups = {}
    for k in panel.names():
        z = members[members.arm.eq(k)].reset_index(drop=True)
        guard(
            frame[KEYS].equals(z[KEYS])
            and z.member.sum() == 20
            and z.used.sum() == cases[k]["used"],
            "名单日期、顺序或启用数量变化",
        )
        groups[k] = z
    return frame, groups


def evaluate(frame, groups, record):
    h = record["horizon"]
    status = record["status"]
    guard(
        record["entry"] == safeguard.SESSION
        and record["end"] == shadow.DUE[h]
        and status in ("pending", "need_snapshot", "observed", "insufficient"),
        "随访时钟或状态异常",
    )
    out = {k: record[k] for k in ("horizon", "entry", "end", "status")}
    out.update(
        eligible=len(frame),
        used=None,
        missing=None,
        snapshot=None,
        checksum=None,
        method=METHOD,
        baskets={},
        differences={},
    )
    vals = None
    if status in ("observed", "insufficient"):
        y = _snapshot(record, frame)
        ok = np.isfinite(y)
        guard(
            (status == "observed") == (ok.sum() >= ceil(len(frame) * 0.8)),
            "到期覆盖率错误",
        )
        vals = pd.Series(y, index=frame.code)
        out.update(
            snapshot=record["snapshot"],
            checksum=record["checksum"],
            used=int(ok.sum()),
            missing=frame.code[~ok].tolist(),
        )
    for k, g in groups.items():
        enabled = bool(g.used.any())
        item = {
            "eligible": int(g.member.sum()),
            "active": enabled,
            "used": None,
            "gross": None,
            "missing": None,
        }
        out["baskets"][k] = item
        refs = [] if k == BASE else statistics.required(k)
        if refs:
            out["differences"][k] = {r: None for r in refs}
        for ref in refs or [BASE]:
            if vals is None:
                continue
            pair = g[["code", "used"]].assign(
                member_price=groups[ref].member, member_single=g.member
            )
            v = extra_watch.outcome(pair, vals, 0.8)
            if ref == BASE:
                guard(v["price"] == record["baskets"][BASE], "原对照观察有差异")
            if not enabled and ref == (SLOW if k.startswith("s_") else BASE):
                guard(g.member.equals(groups[ref].member), "未启用却改名单")
            item.update(
                used=v["single"]["used"], missing=g.code[g.member & ~ok].tolist()
            )
            if status == "observed":
                item["gross"] = v["single"]["gross"]
                if refs:
                    out["differences"][k][ref] = v["difference"]
    return out


def follow():
    frame, groups = locked()
    records = shadow.follow()
    guard([r["horizon"] for r in records] == [5, 20], "缺少观察期限")
    return [evaluate(frame, groups, r) for r in records]
