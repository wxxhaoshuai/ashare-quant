"""Rebuild the point-in-time research panel and a separate, purged label table."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from alpha import OLD, OUT, PLAN, ROOT, daily, endpoint
from alpha.common import digest, guard, read, sha, write

META = ["t", "j", "code", "signal", "execute", "industry", "sample", "state", "price"]
KEYS = ["signal", "code"]
FUTURE = frozenset(
    {
        "y",
        "y5",
        "y20",
        "end5",
        "end20",
        "gain",
        "rank_label",
        "label",
        "observed5",
        "observed20",
        "reject5",
        "reject20",
        "rank_end",
    }
)
TRAIN = ROOT / "tmp" / "alpha" / "train_directional.parquet"
PROTOCOL = OUT / "protocol.json"


def source():
    cfg = read(PLAN)
    guard(cfg["research_only"] and not cfg["trade"], "研究不得交易")
    guard(
        cfg["base"] == list(daily.BASE) and cfg["leaves"] == list(daily.DAILY),
        "因子输入变化",
    )
    for name, checksum in cfg["upstream"].items():
        guard(sha(ROOT / name) == checksum, "来源变化 " + name)
    fits = OLD / "fits.json"
    guard(
        sha(fits) == read(OLD / "completed.json")["files"]["fits.json"],
        "旧模型凭证不符",
    )
    info = read(fits)
    for name, checksum in info["inputs"]["files"].items():
        guard(sha(ROOT / name) == checksum, "历史评分依赖变化 " + name)
    scores = OLD / "scores.parquet"
    guard(sha(scores) == info["sha256"], "原价量表变化")
    df = pd.read_parquet(
        scores,
        columns=META + cfg["base"] + ["value_date", "industry_date", "fit", "gain"],
    )
    guard(
        len(df) == 146537
        and not df.duplicated(KEYS).any()
        and df.signal.is_monotonic_increasing
        and df.signal.nunique() == 509,
        "信号覆盖或顺序变化",
    )
    guard(
        (
            (df.value_date <= df.signal)
            & (df.industry_date < df.signal)
            & (df.fit <= df.signal)
        ).all(),
        "行业、估值或训练日期越界",
    )
    guard(np.isfinite(df.price).all() and df.industry.notna().all(), "评分或行业缺失")
    return df, cfg


def epoch(execute, cfg):
    out = np.full(len(execute), "", object)
    for name, (a, b) in cfg["epochs"].items():
        match = execute.between(a, b).to_numpy()
        guard((out[match] == "").all(), "重叠的检验期")
        out[match] = name
    out[execute.eq("").to_numpy()] = "snapshot"
    guard((out != "").all(), "执行日超出研究区间")
    return out


def labels(p, df, cfg):
    """Daily open observations are not fills. Bounds and liquidity are in the ledger."""
    days = np.asarray(p.days)
    t, j = df.t.to_numpy(), df.j.to_numpy()
    guard(
        np.array_equal(p.codes[j], df.code) and np.array_equal(days[t], df.signal),
        "标签证券或日期错位",
    )
    first = t + 1
    clock = np.full(len(df), "", object)
    live = first < len(days)
    clock[live] = days[first[live]]
    guard(np.array_equal(clock, df.execute), "执行时钟错位")
    labels = df[KEYS].reset_index(drop=True).copy()
    label_epoch = epoch(df.execute, cfg)
    labels["epoch"] = label_epoch
    for h in cfg["evaluation"]["horizons"]:
        pos = first + h
        before = pos < len(days)
        last = np.full(len(df), "", object)
        last[before] = days[pos[before]]
        keep = (label_epoch == epoch(pd.Series(last), cfg)) & before
        loc = np.flatnonzero(before)
        joint = p.open_active[first[loc], j[loc]] & p.open_active[pos[loc], j[loc]]
        ix = loc[joint]
        y = np.full(len(df), np.nan)
        y[ix] = p.adj_open[pos[ix], j[ix]] / p.adj_open[first[ix], j[ix]] - 1
        guard(np.isfinite(y[ix]).all() and (y[ix] > -1).all(), "未来收益非法")
        if h == 20:
            guard(
                np.array_equal(y, df.gain.to_numpy(), equal_nan=True),
                "20日端点与上游收益不符",
            )
        labels[f"end{h}"] = np.where(keep, last, "")
        # Verify the unfiltered upstream label first. This is a separate table
        # so a later suspension or lock cannot change ranks or membership.
        reason = np.full(len(df), "", object)
        reason[keep & ~np.isfinite(y)] = "no_open"
        pairs = np.flatnonzero(keep & np.isfinite(y))
        entry = endpoint.rejected(p, first[pairs], j[pairs], True)
        exit_rule = endpoint.rejected(p, pos[pairs], j[pairs], False)
        reason[pairs] = np.where(entry != "", entry, exit_rule)
        labels[f"reject{h}"] = reason
        labels[f"observed{h}"] = np.where(keep, y, np.nan)
        labels[f"y{h}"] = np.where(keep & (reason == ""), y, np.nan)
    return labels


def prepare(funding=None):
    from features import Market
    from growth.inputs import market

    raw, cfg = source()
    parts = []
    ys = []
    receipts = []
    for recent in (False, True):
        m = Market("all") if recent else market()
        df = raw.loc[raw["sample"].ne("dev") == recent].reset_index(drop=True)
        piece = df[META + cfg["base"]].copy()
        y = labels(m.panel, df, cfg)
        piece["epoch"] = y["epoch"].copy()
        extra = daily.build(m.panel, piece)
        views = [piece, extra]
        if funding is not None:
            money, audit = funding(m.panel, piece)
            views.append(money)
            receipts.append(audit)
        parts.append(pd.concat(views, axis=1))
        ys.append(y)
        del m
    frame = pd.concat(parts, ignore_index=True)
    target = pd.concat(ys, ignore_index=True)
    guard(
        frame[KEYS].equals(raw[KEYS])
        and frame[KEYS + ["epoch"]].equals(target[KEYS + ["epoch"]]),
        "日线样本或标签顺序变化",
    )
    return frame, target, receipts


def training(frame, target, cfg):
    guard(frame[KEYS + ["epoch"]].equals(target[KEYS + ["epoch"]]), "训练标签错位")
    ix = (frame.epoch == "train") & target.end20.ne("")
    first, last = cfg["epochs"]["train"]
    guard(
        (
            frame.loc[ix, "execute"].between(first, last)
            & (frame.loc[ix, "execute"] > frame.loc[ix, "signal"])
            & (target.loc[ix, "end20"] > frame.loc[ix, "execute"])
            & (target.loc[ix, "end20"] <= last)
        ).all(),
        "训练标签越界",
    )
    x = frame.loc[ix, KEYS + ["industry"] + cfg["base"] + cfg["leaves"]].copy()
    x.insert(3, "y", target.loc[ix, "y20"])
    guard(x.signal.nunique() >= 240 and x.y.notna().mean() >= 0.95, "训练不足")
    return x.reset_index(drop=True)


def export_train():
    x, y, _ = prepare()
    train = training(x, y, read(PLAN))
    write(TRAIN, train.to_parquet(index=False, compression="zstd"))
    print(
        "训练",
        len(train),
        train.signal.nunique(),
        train.signal.min(),
        train.signal.max(),
        train.y.count(),
        sha(TRAIN),
    )
    print(x.groupby("epoch").size())
    print(y.groupby("epoch")[["y5", "y20"]].count())


def protocol(spec, create=False):
    """A local, timestamped commitment to the hypotheses. Not external registration."""
    cfg = read(PLAN)
    values = {
        "plan": cfg,
        "plan_sha256": sha(PLAN),
        "spec": spec,
        "spec_digest": digest(spec),
    }
    if create and not PROTOCOL.exists():
        when = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
        write(PROTOCOL, dict(values, locked=when), sealed=True)
    prior = read(PROTOCOL)
    guard(prior == dict(values, locked=prior["locked"]), "预设方案与归档不同")
    return prior
