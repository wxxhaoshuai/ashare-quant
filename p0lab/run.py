"""Freeze all arms before evaluation. No simulator, account or network operations."""

from importlib.metadata import version

import pandas as pd

from alpha import accounts, ledger_check, replay, safeguard, storage
from alpha.common import guard, read, sha, write
from p0 import ARCHIVE, R1, WATCH, freeze, study
from p0lab import BOOKS, HERE, PANEL, PLAN, PROTOCOL, check, panel, statistics

OPEN = safeguard.SESSION + "T09:30:00"
CORE = ("__init__", "demand", "supply", "panel", "check", "statistics", "run")
FILES = ("features", "flags", "coverage", "scores", "members")


def specifications():
    cfg = read(PLAN)
    guard(
        cfg["new_raw"] == len(panel.registry()) == 6
        and cfg["new_effective"] == len(panel.catalog()) == 12
        and cfg["allow_orders"] is False
        and cfg["trade"] is False
        and cfg["paper_only_observation"] is True
        and cfg["method"]["seed"] == cfg["rank_seeds"][0]
        and len(set(cfg["rank_seeds"] + cfg["account_seeds"])) == 6,
        "配置异常",
    )
    study.done()
    previous = (R1, WATCH, freeze.INPUTS, ARCHIVE)
    return {
        "plan": cfg,
        "parameters": sha(PLAN),
        "catalog": panel.catalog(),
        "order": list(panel.names()),
        "source": {k: sha(HERE / (k + ".py")) for k in CORE},
        "upstream": {p.name: sha(p / "complete.json") for p in previous},
        "packages": {
            n: version(n) for n in ["pandas", "numpy", "scipy", "pyarrow", "duckdb"]
        },
    }


def register(new=False):
    expected = specifications()
    if new and not PROTOCOL.exists():
        now = storage.clock()
        guard(
            now[:19] < OPEN and not BOOKS.exists() and not PANEL.exists(),
            "开盘或评估后不补登记",
        )
        write(PROTOCOL, {**expected, "locked": now}, sealed=True)
    rec = read(PROTOCOL)
    guard(
        rec == {**expected, "locked": rec["locked"]} and rec["locked"][:19] < OPEN,
        "登记时点、版本、代码或输入发生变化，拒绝沿用原研究",
    )
    return rec


def panel_sources(new=False):
    register(new)
    return {
        "design": sha(PROTOCOL),
        "trade": False,
        "signal": safeguard.SIGNAL,
        "entry": safeguard.SESSION,
    }


def sources():
    receipt = storage.confirm(PANEL, panel_sources())
    guard(
        read(PROTOCOL)["locked"] <= receipt["created"]
        and receipt["created"][:19] < OPEN,
        "开盘前冻结时序不符",
    )
    return {"design": sha(PROTOCOL), "inputs": sha(PANEL / "complete.json")}


def done():
    seal = storage.confirm(BOOKS, sources())
    guard(seal["created"] >= read(PANEL / "complete.json")["created"], "评估早于观察")
    return seal


def prepare(*, verify=False, deep=False):
    repeat = verify or PANEL.exists()
    key = panel_sources(new=not repeat)
    if repeat:
        sources()
    guard(
        repeat or (storage.clock()[:19] < OPEN and not BOOKS.exists()),
        "不能补写盘前评分",
    )
    with replay.snapshot(PANEL, key) if repeat else storage.publish(PANEL) as root:
        data = panel.build(read(PLAN), deep=deep)
        report = check.confirm(data)
        guard(set(FILES) == set(data), "盘前表范围错误")
        for k, df in data.items():
            storage.table(root / (k + ".parquet"), df, repeat)
        storage.document(root / "check.json", report, repeat)
        guard(key == panel_sources(), "评分期间输入变化")
        if not repeat:
            storage.seal(root, key)
            guard(
                read(root / "complete.json")["created"][:19] < OPEN,
                "未在开盘前完成封存",
            )
    print("已核对盘前观察及历史评分", report["mixed_values"], "项", flush=True)
    return sources()


def _compute(folder, repeat):
    cfg = read(PLAN)
    data = {k: pd.read_parquet(PANEL / (k + ".parquet")) for k in FILES}
    checked = check.confirm(data)
    storage.document(PANEL / "check.json", checked, True)
    print("跨三轮校正 88 个排序假设，三组固定重抽种子", flush=True)
    rank, weekly = statistics.rank_test(data["features"], cfg)
    storage.table(folder / "weekly.parquet", weekly, repeat)
    scores, coverage = data["scores"], data["coverage"]
    del data, weekly
    print("模拟重放 14 组 × 3 情景 × 15 时段", flush=True)
    apply = accounts.verify if repeat else accounts.evaluate
    book = apply(scores, panel.names(), output=folder / "books")
    guard(
        book["audit"]["accounts"] == 630 and book["audit"]["max_difference_fen"] == 0,
        "账本重放有误",
    )
    print("独立核对交易明细、现金和回撤", flush=True)
    ledger = ledger_check.compare(folder / "books")
    guard(
        ledger["accounts"] == 630
        and ledger["days"] == 315000
        and ledger["max_money_error_fen"] == 0,
        "独立账本核对有误",
    )
    print("逐分核对盈亏来源并联合校正 196 列相对收益", flush=True)
    result, tables = statistics.decide(rank, book, coverage, cfg)
    for name, df in tables.items():
        storage.table(folder / (name + ".parquet"), df, repeat)
    summary = {
        "id": cfg["id"],
        "arms": panel.names(),
        "order": list(panel.names()),
        "rank": rank,
        "result": result,
        "ledger": ledger,
        "score_audit": checked,
        "trade": False,
        "promote": False,
    }
    storage.document(folder / "summary.json", summary, repeat)


def run(*, verify=False):
    repeat = verify or BOOKS.exists()
    key = sources()
    with replay.snapshot(BOOKS, key) if repeat else storage.publish(BOOKS) as root:
        _compute(root, repeat)
        guard(key == sources(), "期间输入改变")
        if not repeat:
            storage.seal(root, key)
    done()
    return read(BOOKS / "summary.json")
