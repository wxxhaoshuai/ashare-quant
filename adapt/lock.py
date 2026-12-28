"""Freeze the hypothesis, the input panel and observation, then run isolated ledgers."""

from importlib.metadata import version

import pandas as pd

from adapt import (
    ARMS,
    BOOKS,
    DESIGN,
    EXPERTS,
    HERE,
    HOME,
    LOOP,
    PANEL,
    PLAN,
    PRIMARY,
    ROOT,
    books,
    router,
    source,
)
from alpha import replay, safeguard, storage
from alpha.common import guard, read, sha, write
from p0 import R1

OPEN = safeguard.SESSION + "T09:30:00"
RECEIPT = HOME / "ledgers.json"
TABLES = ("raw", "targets", "scored", "decisions", "events", "watch")


def recipe():
    cfg = read(PLAN)
    guard(
        cfg["trade"] is False
        and cfg["promote"] is False
        and cfg["research_only"]
        and list(EXPERTS) == cfg["experts"]
        and cfg["primary"] == PRIMARY
        and list(LOOP) == list(cfg["refs"])
        and len(ARMS) == 12
        and cfg["target"] == {"years": 2, "multiple": 2, "max_drawdown": 0.25},
        "研究范围或目标已变",
    )
    labels = R1 / "labels.parquet"
    guard(
        sha(labels) == read(R1 / "complete.json")["files"][labels.name], "五日标签已变"
    )
    safeguard.verify_inputs()
    paths = [
        HERE / (name + ".py")
        for name in ("__init__", "router", "books", "source", "lock")
    ]
    paths += [
        ROOT / "alpha" / (name + ".py")
        for name in (
            "ledger_check",
            "contribution",
            "periods",
            "validation",
            "storage",
            "replay",
            "safeguard",
        )
    ]
    paths += [
        labels,
        R1 / "complete.json",
        PLAN,
        ROOT / "growth/exits.py",
        ROOT / "data/dev/bars.parquet",
        ROOT / "data/all/bars.parquet",
    ]
    return {
        "plan": cfg,
        "arms": ARMS,
        "order": list(ARMS),
        "versions": {
            k: version(k)
            for k in ("pandas", "numpy", "scipy", "duckdb", "pyarrow", "lightgbm")
        },
        "source": {
            **source.inputs(),
            **{str(p.relative_to(ROOT)): sha(p) for p in paths},
        },
        "engine": books._sources(),
        "signal": safeguard.SIGNAL,
        "entry": safeguard.SESSION,
    }


def register(*, create=False):
    spec = recipe()
    if create and not DESIGN.exists():
        now = storage.clock()
        guard(
            not PANEL.exists() and not BOOKS.exists() and now[:19] < OPEN,
            "评估或开盘后不能补登记",
        )
        write(DESIGN, {**spec, "created": now}, sealed=True)
    old = read(DESIGN)
    guard(
        old == {**spec, "created": old["created"]} and old["created"][:19] < OPEN,
        "与登记的规则、来源或引擎不一致",
    )
    return {"design": sha(DESIGN), "trade": False}


def snapshot(*, verify=False):
    repeat = verify or PANEL.exists()
    key = register(create=not repeat)
    with replay.snapshot(PANEL, key) if repeat else storage.publish(PANEL) as out:
        history = source.history()
        live = source.snapshot()
        raw = pd.concat([history, live], ignore_index=True)
        y = router.targets()
        x, d, e = router.score(raw, y)
        w = router.baskets(x.tail(len(live)))
        guard(
            len(history) == 146239
            and len(w) == 3600
            and len(d) == 6108
            and len(e) == 504,
            "封存范围与历史时钟不一致",
        )
        # Recompute with a truncated event store. The suffix, including unresolved
        # outcomes from already visible signals, is unavailable to each cutoff.
        results = []
        for cutoff in (
            "2017-08-25",
            "2021-12-31",
            "2024-09-30",
            "2025-02-28",
            "2026-12-04",
        ):
            n = int(history.signal.le(cutoff).sum())
            prefix = y.iloc[:n].copy()
            later = prefix.end5.ge(cutoff)
            prefix.loc[later, ["end5", "reject5"]] = ""
            prefix.loc[later, ["y5", "observed5"]] = float("nan")
            partial, choices, _ = router.score(raw.iloc[:n], prefix)
            pd.testing.assert_frame_equal(partial, x.iloc[:n], check_exact=True)
            pd.testing.assert_frame_equal(
                choices, d.iloc[: len(choices)], check_exact=True
            )
            results.append(
                {
                    "end": history.signal.iloc[n - 1],
                    "cut": cutoff,
                    "rows": n,
                    "unreleased": int(later.sum()),
                }
            )
        for name, data in zip(TABLES, (raw, y, x, d, e, w), strict=True):
            storage.table(out / (name + ".parquet"), data, repeat)
        storage.document(out / "cutoffs.json", results, repeat)
        guard(key == register(), "生成截面期间输入变化")
        if not repeat:
            storage.seal(out, key)
        guard(read(out / "complete.json")["created"][:19] < OPEN, "观察封存在开盘后")
    return inputs()


def inputs():
    stamp = storage.confirm(PANEL, register())
    guard(
        read(DESIGN)["created"] <= stamp["created"] and stamp["created"][:19] < OPEN,
        "周末封存时间无效",
    )
    return {"inputs": sha(PANEL / "complete.json"), "trade": False}


def ledgers(*, verify=False):
    repeat = verify or BOOKS.exists()
    key = inputs()
    x = pd.read_parquet(PANEL / "scored.parquet")
    old = x[x["sample"].ne("snapshot")].reset_index(drop=True)
    print("按已封存排名重放 12 组 × 3 情景 × 75 个独立账本", flush=True)
    out = (books.verify if repeat else books.evaluate)(old, ARMS, output=BOOKS)
    guard(
        inputs() == key
        and out["audit"]["accounts"] == 2700
        and out["audit"]["max_difference_fen"] == 0,
        "回放期间输入变化或账目不一致",
    )
    payload = {
        **key,
        "summary": sha(BOOKS / "summary.json"),
        "files": sha(BOOKS / "receipt.json"),
    }
    if not verify and not RECEIPT.exists():
        write(RECEIPT, {**payload, "created": storage.clock()}, sealed=True)
    guard(
        read(RECEIPT) == {**payload, "created": read(RECEIPT)["created"]},
        "账本与记录不同",
    )
    return out["audit"]


def verified():
    key = inputs()
    rec = read(RECEIPT)
    guard(
        rec
        == {
            **key,
            "summary": sha(BOOKS / "summary.json"),
            "files": sha(BOOKS / "receipt.json"),
            "created": rec["created"],
        }
        and read(PANEL / "complete.json")["created"] <= rec["created"]
        and read(BOOKS / "receipt.json") == {"files": books._files(BOOKS)}
        and not any(p.is_symlink() for p in BOOKS.rglob("*")),
        "账本、来源、日期或文件不匹配",
    )
    return {"ledgers": sha(RECEIPT), "trade": False}
