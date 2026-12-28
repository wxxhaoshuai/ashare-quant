"""Rebuild 2021-onward quotes from the same vintages as the phase 5 event study."""

from bisect import bisect_left
from types import SimpleNamespace

import numpy as np
import pandas as pd

from features import Market, Panel
from growth.design import load
from growth.exits import extensions
from ingest import DATA, ROOT, sha
from quality import LOCK, plan
from quality.snapshot import record_path
from reconcile import checked
from surprise.study import window
from universe import identifier


def history():
    record = record_path()
    study = load(record)["study"]
    rules = plan()
    checked(
        sha(record) == load(LOCK)["source"],
        "第五阶段快照已更新，请使用锁定版本或另建研究",
    )
    checked(
        study["through"] == rules["end"] and study["benchmark"] == "H00300",
        "基准窗口已变",
    )
    for name, expected in study["inputs"].items():
        checked(sha(ROOT / name) == expected, "行情或日历指纹变化 " + name)
    early, late = Market("dev"), Market("all")
    checked(
        early.days == late.days[: len(early.days)] and late.last == rules["end"],
        "交易日历不符",
    )
    checked(
        early.cfg == late.cfg and late.cfg["capital_cny"] == 1_000_000, "资金口径变化"
    )
    boundary = early.last
    checked(
        boundary == "2024-12-31" and max(early.actions) <= boundary < min(late.actions),
        "分红跨界",
    )
    days = late.days
    begin = bisect_left(days, rules["start"])
    checked(begin >= 21 and days[begin - 1] == "2020-12-31", "缺少期初记录")
    # Load the two panel files against the manifests checked by Market.
    recent = pd.read_parquet(DATA / "all/bars.parquet")
    past = pd.read_parquet(DATA / "dev/bars.parquet")
    frame = pd.concat(
        [past, extensions(), recent.loc[recent.date > boundary]], ignore_index=True
    )
    checked(not frame.duplicated(["code", "date"]).any(), "股票日期重复")
    frame = frame.loc[frame.date >= days[begin - 21]]
    checked(
        frame[["open_active", "tradestatus", "close", "isST"]].notna().all().all(),
        "行情字段缺失",
    )
    prices = Panel(frame, days)
    ref = late.index["H00300"].reindex(days[begin - 1 :])
    prev = early.index["H00300"].reindex([d for d in ref.index if d <= boundary])
    checked(
        prev.equals(ref.loc[prev.index]) and (ref > 0).all(), "基准不完整或版本不同"
    )
    index = late.index["H00300"].reindex(days).to_numpy(float)
    return SimpleNamespace(
        days=days,
        begin=begin,
        cfg=late.cfg,
        panel=prices,
        index=index,
        actions={**early.actions, **late.actions},
        conversions={x["effective"]: x for x in load(ROOT / "conversions.json")},
    )


def verify_window(m, event, saved):
    p = m.panel
    j = p.j[identifier(event["code"])]
    # Panel uses zero, study uses NaN, for a missing quote.
    prices = (
        np.where(p.c[:, j] > 0, p.c[:, j], np.nan),
        np.where(p.prev[:, j] > 0, p.prev[:, j], np.nan),
        p.active[:, j],
    )
    actual = window(m.days, m.index, prices, event["date"], saved["horizon"])
    checked(
        all(saved[k] == val for k, val in actual.items()),
        "事件回报重算不符 " + event["key"],
    )
    checked(
        m.days[m.begin] <= actual["entry"] <= m.days[-1]
        and actual["entry"] > event["date"],
        "事件落在研究期外",
    )
    return actual
