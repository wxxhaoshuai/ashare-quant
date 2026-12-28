"""Immutable research run and deterministic replay. No connection to paper trading."""

import pandas as pd

from alpha import accounts, ledger_check, replay, storage
from alpha.common import guard, read, sha, write
from p0 import ARCHIVE, HERE, HOME, PROTOCOL, R1, WATCH, data, evidence, freeze

SOURCE = HOME / "evaluation.json"


def evidence_sources():
    key = freeze.protocol()
    inputs = freeze.input_check()
    guard(
        key["locked"] <= read(WATCH / "complete.json")["created"] <= inputs["created"],
        "研究登记、观察及评分时间倒置",
    )
    return {
        "observation": sha(WATCH / "complete.json"),
        "features": sha(freeze.INPUTS / "complete.json"),
        "protocol": sha(PROTOCOL),
        "code": {
            k: sha(HERE / (k + ".py")) for k in ("evidence", "stability", "study")
        },
    }


def register(new=False):
    record = evidence_sources()
    if new and not SOURCE.exists():
        guard(not ARCHIVE.exists(), "不能回填评估版本")
        write(SOURCE, {"inputs": record, "locked": storage.clock()}, sealed=True)
    guard(record == read(SOURCE)["inputs"], "依赖版本与预定评估不同")
    return {"config": sha(SOURCE), "definition": sha(PROTOCOL), "execution": record}


def done():
    return storage.confirm(ARCHIVE, register())


def _compute(root, repeat):
    spec = read(PROTOCOL)
    cfg = spec["plan"]
    cat = data.catalog()
    frame = pd.read_parquet(freeze.INPUTS / "features.parquet")
    labels = pd.read_parquet(R1 / "labels.parquet")
    print("同一交易时钟，跨两轮校正 76 项排序检验", flush=True)
    primary, weekly = evidence.rank_test(frame, labels, cat, cfg["method"])
    storage.table(root / "weekly.parquet", weekly, repeat)
    print("逐周复核与既有 49 项及基线排名的相似度", flush=True)
    proximity = evidence.neighborhood(frame, cat)
    scores = pd.read_parquet(freeze.INPUTS / "scores.parquet")
    counts = pd.read_parquet(freeze.INPUTS / "coverage.parquet")
    info = read(freeze.INPUTS / "summary.json")
    guard(spec["arms"] == info["ids"], "因子与账户对应有误")
    usage = freeze.legacy_order(frame, cat, scores, counts, cfg["mixing"])
    guard(usage == info["usage"], "混合与回退复算不符")
    del labels, weekly, frame
    print("对照及全部候选逐笔重放 · 28 组 × 3 种成本与资金假设 × 15 个时段", flush=True)
    folder = root / "books"
    apply = accounts.verify if repeat else accounts.evaluate
    book = apply(scores, info["arms"], output=folder)
    guard(
        book["audit"]["accounts"] == 1260 and book["audit"]["max_difference_fen"] == 0,
        "历史账本复核失败",
    )
    print("独立 SQL 重算每个历史账户日的现金权益、费用及回撤", flush=True)
    bookcheck = ledger_check.compare(folder)
    guard(
        bookcheck["accounts"] == 1260 and bookcheck["max_money_error_fen"] == 0,
        "独立账本核验缺失",
    )
    print("两轮联合复核 146 列收益增量，检查年度与剔除最佳周后的表现", flush=True)
    result, tables = evidence.score_accounts(book, counts, spec["arms"], primary, cfg)
    for name, table in tables.items():
        storage.table(root / (name + ".parquet"), table, repeat)
    checks = result["checks"]
    passed = {
        k: [f for f in sorted(cat) if checks[f][k]]
        for k in (
            "coverage",
            "net",
            "account",
            "ordering",
            "increment",
            "prefunded",
            "drop_week",
            "stable_extra",
            "joint",
            "stable",
        )
    }
    summary = {
        "id": cfg["id"],
        "catalog": cat,
        "order": spec["order"],
        "arms": spec["arms"],
        "sort": primary,
        "close": proximity,
        "returns": result,
        "passed": passed,
        "ledger": bookcheck,
        "usage": usage,
        "trade": False,
        "auto_promote": False,
    }
    storage.document(root / "summary.json", summary, repeat)
    return summary


def run(verify=False):
    repeat = ARCHIVE.exists() or verify
    inputs = register(new=not repeat)
    if repeat:
        guard(ARCHIVE.is_dir(), "历史复核资料尚未封存")
    with (
        replay.snapshot(ARCHIVE, inputs) if repeat else storage.publish(ARCHIVE)
    ) as folder:
        _compute(folder, repeat)
        guard(inputs == register(), "运行期间输入或程序变化")
        if not repeat:
            storage.seal(folder, inputs)
    done()
    return read(ARCHIVE / "summary.json")


def status():
    done()
    s = read(ARCHIVE / "summary.json")
    print("第二轮历史研究 · 仅研究观察")
    for test, k in (
        ("两段达到启用周数", "coverage"),
        ("排序与分组证据", "ordering"),
        ("扣费与回撤含覆盖", "account"),
        ("增量联合区间", "increment"),
        ("全部联合要求", "joint"),
        ("加强稳定性", "stable"),
    ):
        print(
            test, len(s["passed"][k]), "/", len(s["catalog"]), " ".join(s["passed"][k])
        )
    print(
        "账户日",
        s["ledger"]["days"],
        "最大差额",
        s["ledger"]["max_money_error_fen"],
        "分。所有结果与模拟盘隔离。",
    )


if __name__ == "__main__":
    run()
    status()
