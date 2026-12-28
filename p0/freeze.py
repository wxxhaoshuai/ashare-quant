"""Record the definitions and every pre-open watchlist before looking at returns."""

from contextlib import nullcontext
from importlib.metadata import version

import numpy as np
import pandas as pd

from alpha import contribution, safeguard, storage
from alpha.common import digest, guard, read, sha, write
from alpha.panel import FUTURE
from p0 import ARCHIVE, DATES, HERE, HOME, PLAN, PROTOCOL, WATCH, data

INPUTS = HOME / "features"
START = safeguard.SESSION + "T09:30:00"
CORE = (
    "__init__",
    "tape",
    "credit",
    "minutes",
    "resilience",
    "combos",
    "walk",
    "data",
    "freeze",
)


def settings():
    cfg = read(PLAN)
    cat = data.catalog()
    return {
        "plan": cfg,
        "catalog": cat,
        "order": list(cat),
        "arms": contribution.keys(cat),
        "code": {n: sha(HERE / (n + ".py")) for n in CORE},
        "upstream": data.upstream(),
        "packages": {
            p: version(p) for p in ["numpy", "scipy", "pandas", "pyarrow", "duckdb"]
        },
    }


def protocol(create=False):
    expected = settings()
    if create and not PROTOCOL.exists():
        guard(
            not any(p.exists() for p in (ARCHIVE, WATCH, INPUTS)),
            "研究已有结果，不能事后登记",
        )
        write(PROTOCOL, dict(expected, locked=storage.clock()), sealed=True)
    locked = read(PROTOCOL)
    guard(
        locked == dict(expected, locked=locked["locked"]),
        "研究配置、候选代码或上游版本变化，请另建版本",
    )
    return locked


def watch_inputs():
    return {
        "protocol": sha(PROTOCOL),
        "entry": safeguard.SESSION,
        "signal": safeguard.SIGNAL,
        "origin": read(PLAN)["observation_sha256"],
        "trade": False,
    }


def watch_check():
    receipt = storage.confirm(WATCH, watch_inputs())
    guard(
        read(PROTOCOL)["locked"] <= receipt["created"]
        and receipt["created"][:19] < START,
        "独立观察未在首日开盘前封存",
    )
    return receipt


def input_sources():
    return {"protocol": sha(PROTOCOL), "watch": sha(WATCH / "complete.json")}


def input_check():
    watch_check()
    return storage.confirm(INPUTS, input_sources())


def legacy_order(frame, cat, scores, usage, cfg):
    """Independent pandas rank reconstruction and full fallback verification."""
    cols = sorted(cat)
    ids = contribution.keys(cat)
    f = frame.loc[frame.epoch.isin(DATES)].reset_index(drop=True)
    guard(
        f[data.KEYS].equals(scores[data.KEYS]) and not set(scores) & FUTURE,
        "评分顺序或未来字段异常",
    )
    day = f.signal

    def rank(z):
        return (z.groupby(day).rank(method="average") - 0.5) / z.groupby(day).transform(
            "count"
        )

    raw = f[cols].mul([cat[k]["direction"] for k in cols], axis=1)
    raw_rank = rank(raw)
    pool = day.groupby(day).transform("size")
    on = (
        raw.notna()
        .groupby(day)
        .transform("sum")
        .ge(np.ceil(pool * cfg["minimum_coverage"]), axis=0)
    )
    mask = raw.notna() & on
    baseline = rank(f.price)
    computed = (
        raw_rank.mul(cfg["extra"])
        .add(baseline * (1 - cfg["extra"]), axis=0)
        .where(mask, baseline, axis=0)
    )
    actual = scores[list(ids.values())].set_axis(cols, axis=1)
    np.testing.assert_allclose(actual, computed, atol=2e-15, rtol=0)
    aligned = usage.set_index(["signal", "factor"]).sort_index()
    guard(aligned.index.is_unique, "启用周重复")
    pd.testing.assert_frame_equal(
        aligned.used.unstack(),
        mask.groupby(day).sum(),
        check_names=False,
        check_dtype=False,
    )
    guard(aligned.active.eq(aligned.used.gt(0)).all(), "启用标记与股票数不符")
    changed = (
        actual.groupby(day)
        .rank()
        .ne(baseline.groupby(day).rank(), axis=0)
        .groupby(day)
        .sum()
    )
    guard(
        (changed[~on.groupby(day).first()].fillna(0) == 0).to_numpy().all(),
        "未启用的股票周改变了排序",
    )
    return {
        "individual_scores": int(actual.size),
        "max_difference": float((computed - actual).abs().max().max()),
        "weeks": day.nunique(),
        "inactive": int((~aligned.active).sum()),
    }


def _write(root, inputs, tables, obj, check, preopen=False):
    guard(check or not root.exists(), "不可覆盖已有资料")
    if check:
        storage.confirm(root, inputs)
    else:
        guard(not preopen or storage.clock()[:19] < START, "不可补写过期的观察名单")
    with nullcontext(root) if check else storage.publish(root) as folder:
        for key, val in tables.items():
            storage.table(folder / (key + ".parquet"), val, check)
        storage.document(folder / "summary.json", obj, check)
        if not check:
            storage.seal(folder, inputs)
            guard(
                not preopen or read(folder / "complete.json")["created"][:19] < START,
                "封存时间过晚",
            )
    return storage.confirm(root, inputs)


def prepare(deep=False, verify=False):
    locked = protocol(create=not verify)
    cat = data.catalog()
    cfg = locked["plan"]
    if verify:
        input_check()
    x, live, y, meta, fits = data.transform(deep=deep)
    guard(
        x[data.KEYS].equals(y[data.KEYS])
        and not set(x) & FUTURE
        and not set(live) & FUTURE,
        "不应把收益写进信号",
    )
    members, summary = data.watch_scores(live, cat, cfg)
    info = {
        "clock": safeguard.SIGNAL,
        "order": list(cat),
        "entry": safeguard.SESSION,
        "scope": "静态等权观察，仅在达到覆盖门槛且到期后核算，不参与委托。",
        "baseline_only": [k for k, v in summary.items() if not v["active"]],
        "items": summary,
        "plain": int(live.plain_pair.sum()),
        "robust": int(live.strict_pair.sum()),
        "paired": int(live.eligible_pair.sum()),
        "alert": int(live._credit_alert.sum()),
        "trade": False,
    }
    future = {
        "stocks": live,
        "members": members,
        "fits": fits[fits.signal.eq(safeguard.SIGNAL)].reset_index(drop=True),
    }
    _write(WATCH, watch_inputs(), future, info, verify or WATCH.exists(), preopen=True)
    watch_check()
    print(
        f"全部单项观察已复核 · {len(members):,} 个排名 · {info['paired']} 只可比 · 删日后仍同时满足 {info['robust']} 只",
        flush=True,
    )
    scores, arms, coverage = contribution.portfolios(x, cat, cfg["mixing"])
    usage = legacy_order(x, cat, scores, coverage, cfg["mixing"])
    guard(
        len(scores) == 74973 and len(arms) == 28 and usage["weeks"] == 252,
        "回测评分范围有误",
    )
    now = {
        "arms": arms,
        "ids": locked["arms"],
        "usage": usage,
        "funding": meta,
        "rows": len(x),
    }
    tables = {"features": x, "fits": fits, "scores": scores, "coverage": coverage}
    guard(digest(protocol()) == digest(locked), "输入发生变化")
    _write(INPUTS, input_sources(), tables, now, verify or INPUTS.exists())
    print(
        f"锁定 {len(cat)} 项 · {usage['individual_scores']:,} 个历史混合评分 · 回退核验通过",
        flush=True,
    )
    return input_check()
