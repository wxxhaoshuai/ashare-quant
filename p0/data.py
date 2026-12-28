"""Replay R1 inputs only. No aggregate results, scores from R2 or live accounts."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from alpha import PLAN as FIRST_PLAN
from alpha import (
    extra_watch,
    funding,
    live_panel,
    minute_factors,
    panel,
    safeguard,
    shadow,
    storage,
)
from alpha import run as old_run
from alpha.common import guard, read, sha
from alpha.daily import CONTROLS
from p0 import (
    BASE,
    PLAN,
    R1,
    ROOT,
    combos,
    credit,
    minutes,
    resilience,
    tape,
    walk,
)

FAMILIES = {
    "tape": tape,
    "credit": credit,
    "minutes": minutes,
    "resilience": resilience,
    "composite": combos,
    "walk": walk,
}
KEYS = ["signal", "code"]
INDEX = ["t", "j", *KEYS, "industry"]
HEAD = list(
    dict.fromkeys(
        [
            *panel.META,
            "epoch",
            *CONTROLS,
            "_strict",
            "_credit_alert",
            "_credit_last",
            "f_fraction",
            *minute_factors.FACTORS,
        ]
    )
)
MARKS = ["name", "member_price", "rank_price", "pressure", "participation"]


def catalog():
    cat = {
        k: {"name": spec[0], "formula": spec[1], "direction": spec[2], "family": family}
        for family, module in FAMILIES.items()
        for k, spec in module.FACTORS.items()
    }
    guard(
        Counter(x["family"] for x in cat.values()) == read(PLAN)["counts"]
        and all(x["direction"] in (-1, 1) for x in cat.values()),
        "候选数量、分组或方向有误",
    )
    return cat


def upstream():
    cfg = read(PLAN)
    note = ROOT / cfg["revision"]["record"]
    guard(sha(note) == cfg["revision"]["sha256"], "修正记录不一致")
    for f, h in read(note)["original"].items():
        guard(sha(note.parent / f) == h, "首版归档摘要不一致 " + f)
    n = safeguard.verify_inputs()
    guard(
        n == 29
        and cfg["research_only"]
        and not any(cfg[x] for x in ("trade", "simulator_write", "auto_promote")),
        "研究隔离规则变化",
    )
    for base, k in ((R1, "phase1_sha256"), (BASE, "observation_sha256")):
        guard(sha(base / "complete.json") == cfg[k], "上一轮归档发生变化")
    guard(
        read(R1 / "complete.json")["inputs"] == old_run.receipts(),
        "上一轮研究输入或程序变化",
    )
    receipt = read(R1 / "complete.json")
    for name in (
        "factors.parquet",
        "labels.parquet",
        "weekly.parquet",
        "increment_weekly.parquet",
        "summary.json",
        "ledgers/summary.json",
        "increment_ledgers/summary.json",
    ):
        guard(sha(R1 / name) == receipt["files"][name], "上一轮输入不符 " + name)
    storage.confirm(BASE, shadow.inputs())
    guard(cfg["goal"] == read(FIRST_PLAN)["goal"], "风控目标变化")
    files = [
        ROOT / p
        for p in (
            "data/all/bars.parquet",
            "data/dev/bars.parquet",
            "data/all/manifest.json",
            "data/dev/manifest.json",
            "conversions.json",
            "growth/inputs.py",
            "growth/design.py",
            "flow/archive.py",
            "alpha/extra_watch.py",
            "alpha/periods.py",
            "alpha/ledger_check.py",
            "alpha/replay.py",
            "forward/clock_cn.py",
            "forward/strategy.py",
        )
    ]
    files.extend([BASE / "complete.json", R1 / "complete.json", PLAN])
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def _view(p):
    names = (
        "days",
        "codes",
        "o",
        "h",
        "low",
        "c",
        "prev",
        "active",
        "amount",
        "volume",
    )
    return SimpleNamespace(**{name: getattr(p, name) for name in names})


def _block(panel_obj, rows, raw):
    p = _view(panel_obj)
    part = rows[INDEX].reset_index(drop=True)
    day = tape.build(p, part)
    fund = credit.build(raw, p, part)
    rob, detail = resilience.build(raw, p, part)
    guard(
        fund.c_trim.notna().equals(rob.r_margin.notna()), "融资完整性与删日下限样本不同"
    )
    guard(
        (
            (detail.pressure_day <= part.signal) & (detail.margin_day < part.signal)
        ).all(),
        "删日归因引用未来日期",
    )
    good = rows._credit_last.notna().to_numpy()
    if good.any():
        t = part.t.to_numpy()[good]
        guard(
            np.array_equal(np.asarray(p.days)[t - 1], rows.loc[good, "_credit_last"]),
            "融资标签日期不同",
        )
    return pd.concat([day, fund, rob, detail], axis=1)


def assemble(deep=False):
    from features import Market
    from growth.inputs import market

    hist = pd.read_parquet(R1 / "factors.parquet", columns=HEAD)
    watch = pd.read_parquet(BASE / "scores.parquet", columns=[*HEAD, *MARKS])
    guard(
        len(hist) == 146537
        and len(watch) == 300
        and len(hist[hist.epoch.isin(["validation", "recent"])]) == 74973,
        "股票池大小异常",
    )
    guard(
        hist.signal.max() < watch.signal.min() == watch.signal.max() == safeguard.SIGNAL
        and watch.execute.eq(safeguard.SESSION).all(),
        "历史与观察日期越界",
    )
    print("核对滞后融资明细、日线和信号时钟", flush=True)
    raw, proof = funding.load_history(deep=deep)
    raw = raw[["date", "code", "buy"]]
    parts = []
    for recent in (False, True):
        m = Market("all") if recent else market()
        rows = hist.loc[(hist["sample"] != "dev") == recent].reset_index(drop=True)
        block = _block(m.panel, rows, raw)
        parts.append(pd.concat([rows, block], axis=1))
        del m
    del raw
    x = pd.concat(parts, ignore_index=True)
    guard(x[KEYS].equals(hist[KEYS]), "日线表键和历史样本不一致")
    p, rows, now, meta = live_panel.read()
    guard(
        rows[panel.META].equals(watch[panel.META])
        and meta["credit"]["last"] < safeguard.SIGNAL,
        "开盘前截面与旧观察错位",
    )
    live = pd.concat([watch, _block(p, watch, now[["date", "code", "buy"]])], axis=1)
    del p, rows, now
    print("重读五分钟记录，仅用原核对通过的股票日", flush=True)
    for piece, is_live in [(x, False), (live, True)]:
        active = piece.signal.ge("2021-12-31")
        m = minutes.build(
            piece.loc[active, KEYS + ["_strict", "m_flow"]].reset_index(drop=True),
            shadow=is_live,
        )
        m.index = piece.index[active]
        piece[list(m)] = m.reindex(piece.index)
        guard(
            not (piece.m_flow.isna() & piece[list(m)].notna().any(axis=1)).any(),
            "不应使用被隔离的分时记录",
        )
        temp = combos.build(piece)
        piece[list(temp)] = temp
        flags = combos.pressure(piece, piece)
        piece[list(flags)] = flags
    guard(not (set(x) | set(live)) & panel.FUTURE, "特征混入未来信息")
    return x, live, proof


def add_forecasts(x, live, y):
    cols = list(
        dict.fromkeys([*KEYS, "industry", *tape.FACTORS, *credit.FACTORS, *CONTROLS])
    )
    frame = pd.concat([x[cols], live[cols]], ignore_index=True)
    empty = live[KEYS].assign(end20="", y20=np.nan)
    labels = pd.concat([y[empty.columns], empty], ignore_index=True)
    learned, fits = walk.build(frame, labels)
    guard(
        len(fits) == 2 * frame.signal.nunique() and (fits.last_end < fits.signal).all(),
        "学习时钟越界",
    )
    guard(not fits.duplicated(["signal", "factor"]).any(), "滚动训练重复")
    for part, learn in ((x, learned.iloc[: len(x)]), (live, learned.iloc[len(x) :])):
        part[list(learn)] = learn.reset_index(drop=True)
        guard(not np.isinf(part[list(catalog())].to_numpy(float)).any(), "异常候选值")
    return fits


def transform(deep=False):
    x, live, proof = assemble(deep)
    y = pd.read_parquet(R1 / "labels.parquet")
    guard(x[KEYS + ["epoch"]].equals(y[KEYS + ["epoch"]]), "标签与特征错位")
    print("依到期日滚动拟合，拒绝同日和未到期样本", flush=True)
    fits = add_forecasts(x, live, y)
    return x, live, y, proof, fits


def watch_scores(live, cat, cfg):
    policy = read(live_panel.SIGNAL)["plan"]["policy"]
    frame, summary = extra_watch.compute(live, cat, policy, cfg["mixing"])
    guard(
        len(frame) == len(live) * len(cat)
        and all(r["selected"] == 20 for r in summary.values()),
        "独立观察股数不符",
    )
    return frame, summary
