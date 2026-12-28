"""Join independently dated, complete snapshots. No sampling based on outcomes."""

from functools import partial

import numpy as np
import pandas as pd

from alpha import (
    PLAN,
    ROOT,
    daily,
    design,
    funding,
    intraday,
    panel,
    symbolic,
    training,
)
from alpha.common import guard, read, sha
from alpha.panel import KEYS


def attach(frame, minutes, definitions, meta, search):
    cfg = read(PLAN)
    catalog = design.catalog(search)
    guard(definitions == design.hypotheses()["minute"], "分时因子注册表变化")
    guard(
        list(minutes) == KEYS + list(definitions)
        and not minutes.duplicated(KEYS).any(),
        "分时列、标识或顺序异常",
    )
    table = ROOT / meta["audit_file"]
    guard(sha(table) == meta["sha256"], "分时审计原表变化")
    audit = pd.read_parquet(table, columns=[*KEYS, "strict"])
    guard(audit[KEYS].equals(minutes[KEYS]), "分时严格子样本错行")
    active = frame.signal.ge(cfg["minute_start"])
    expected = frame.loc[active, KEYS].sort_values(KEYS, ignore_index=True)
    guard(expected.equals(minutes[KEYS]), "分时数据缺周、缺股票或与研究池不符")
    overlay = minutes.assign(_strict=audit["strict"].astype("boolean"))
    x = frame.merge(overlay, on=KEYS, how="left", validate="one_to_one", sort=False)
    guard(x[KEYS].equals(frame[KEYS]), "拼接导致顺序变化")
    leaves = KEYS + ["industry"] + cfg["base"] + cfg["leaves"]
    gp = symbolic.transform(x[leaves], search)
    out = pd.concat([x, gp], axis=1)
    guard(
        out.columns.is_unique
        and set(catalog) <= set(out)
        and not np.isinf(out[list(catalog)].to_numpy()).any(),
        "因子列不完整、重复或含无穷值",
    )
    return out, catalog


def historical(*, deep=False):
    cfg = read(PLAN)
    design.lock()
    print("核对完整五分钟原件与观察池", flush=True)
    minute = intraday.load(first=cfg["minute_start"])
    meta = minute[-1]
    guard(
        meta["rows"] == 75271 and meta["weeks"] == 253 and meta["purpose"] == "history",
        "分时范围不足",
    )
    if deep:
        guard(intraday.verify(first=cfg["minute_start"]) == meta, "逐根分时核验不符")
    print("核对沪深融资历史与可知时间", flush=True)
    raw, credit = funding.load_history(deep=deep)
    x, y, inputs = panel.prepare(partial(funding.build, raw))
    del raw
    print("核验训练集、全部尝试和方向", flush=True)
    search = training.fit(x, y, verify=deep)
    all_x, catalog = attach(x, *minute, search)
    cuts = []
    for epoch, group in all_x.groupby("epoch", sort=False):
        iy = y.loc[group.index]
        cuts.append(
            {
                "epoch": epoch,
                "first": group.signal.min(),
                "last": group.signal.max(),
                "first_execute": group.execute.min(),
                "last_execute": group.execute.max(),
                "rows": len(group),
                "weeks": int(group.signal.nunique()),
                "symbols": int(group.code.nunique()),
                "valid_daily": int(group._mom20.count()),
                "market_states": int(group.state.nunique()),
                "rejected": {
                    str(h): iy.loc[iy[f"reject{h}"].ne(""), f"reject{h}"]
                    .value_counts()
                    .to_dict()
                    for h in cfg["evaluation"]["horizons"]
                },
                "observed": {
                    str(h): int(iy[f"observed{h}"].count())
                    for h in cfg["evaluation"]["horizons"]
                },
                **{
                    f"n{h}": int(iy[f"y{h}"].count())
                    for h in cfg["evaluation"]["horizons"]
                },
                **{
                    f"weeks{h}": int(iy.loc[iy[f"end{h}"].ne(""), "signal"].nunique())
                    for h in cfg["evaluation"]["horizons"]
                },
                **{
                    f"end{h}": iy[f"end{h}"].max()
                    for h in cfg["evaluation"]["horizons"]
                },
            }
        )
    guard(
        all(
            x["end20"] <= cfg["epochs"][x["epoch"]][1]
            for x in cuts
            if x["epoch"] != "snapshot"
        ),
        "跨周期标签",
    )
    return (
        all_x,
        y,
        catalog,
        {"minute": meta, "financing": credit, "joined_credit": inputs, "epochs": cuts},
    )


def forward_slice(*, deep=False):
    from alpha import live_panel

    design.lock()
    trained = read(training.RECORD)
    guard(
        sha(training.SEARCH) == trained["file"]
        and sha(panel.PROTOCOL) == trained["protocol"],
        "训练记录与方案不符",
    )
    search = read(training.SEARCH)
    p, rows, credit, meta = live_panel.read()
    rows["epoch"] = "observation"
    daily_values = daily.build(p, rows)
    fund, audit = funding.build(credit, p, rows, compare=False)
    guard(
        audit["lagged_through"] < meta["signal"] == p.days[-1]
        and meta["signal"] < meta["execute"],
        "独立观察有越界来源",
    )
    x = pd.concat([rows, daily_values, fund], axis=1)
    minute = intraday.shadow()
    guard(
        minute[-1]["purpose"] == "shadow" and minute[-1]["rows"] == len(rows),
        "观察日分时来源或范围有误",
    )
    if deep:
        guard(intraday.verify_shadow() == minute[-1], "观察日逐根分时复算不符")
    ready, catalog = attach(x, *minute, search)
    return (
        ready,
        catalog,
        {"minute": minute[-1], "joined_credit": audit, "origin": meta},
    )
