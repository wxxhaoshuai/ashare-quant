"""Offline discovery and one fixed joint validation. No calls into live execution."""

from contextlib import nullcontext

import pandas as pd

from alpha import (
    OUT,
    PLAN,
    ROOT,
    accounts,
    blend,
    contribution,
    credit_source,
    design,
    diagnostics,
    intraday,
    observed,
    panel,
    safeguard,
    storage,
    training,
    usage,
    validation,
)
from alpha.common import guard, read, sha

HERE = OUT / "r1"
FINISH = HERE / "complete.json"
SUMMARY = HERE / "summary.json"
BOOKS = HERE / "ledgers"
FILES = (
    "common",
    "design",
    "contribution",
    "credit_source",
    "panel",
    "daily",
    "endpoint",
    "funding",
    "intraday",
    "minute_source",
    "minute_factors",
    "observed",
    "symbolic",
    "symbolic_check",
    "training",
    "usage",
    "accounts",
    "blend",
    "diagnostics",
    "validation",
    "run",
    "storage",
)
LEDGER = (
    "flow/accounts.py",
    "flow/pnl.py",
    "flow/history_source.py",
    "flow/margin.py",
    "features.py",
    "growth/trade.py",
    "growth/goals.py",
    "growth/plan.json",
    "growth/peaks.py",
    "growth/audit.py",
    "growth/risk.py",
    "ledger.py",
)


def receipts():
    design.lock()
    paths = [
        panel.PROTOCOL,
        contribution.PROOF,
        OUT / "label_review.json",
        OUT / "search_receipt.json",
        training.SEARCH,
        training.RECORD,
        training.CROSSCHECK,
        credit_source.STAMP,
        credit_source.PRICES,
        intraday.LIBRARY / read(PLAN)["minute_start"] / "manifest.json",
    ]
    paths.extend(ROOT / name for name in LEDGER)
    paths.extend(ROOT / name for name in read(PLAN)["upstream"])
    return {
        **storage.versions(FILES),
        "inputs": {str(p.relative_to(ROOT)): sha(p) for p in paths},
    }


def available():
    return (
        credit_source.STAMP.is_file()
        and (intraday.LIBRARY / read(PLAN)["minute_start"] / "manifest.json").is_file()
    )


def calculate(folder, *, replay=False, deep=False):
    cfg = read(PLAN)
    data, y, cat, info = observed.historical(deep=deep)
    print("生成固定混合排名，保存特征和单独的到期标签", flush=True)
    score, fallback = blend.scores(data, cat, cfg["mix"])
    for key, df in [
        ("factors", data),
        ("labels", y),
        ("scores", score),
        ("fallback", fallback),
    ]:
        storage.table(folder / (key + ".parquet"), df, replay)
    print("五日与二十日截面、行业和风险调整、联合分块抽样", flush=True)
    statistics = validation.weekly(data, y, cat, cfg["evaluation"])
    stats = validation.summarize(statistics, cat, cfg["evaluation"])
    storage.table(folder / "weekly.parquet", statistics, replay)
    print("复核行业回归、非重叠时段、因子相似性及严格分时样本", flush=True)
    sensitivity = diagnostics.supplemental(data, y, cat, statistics, cfg["evaluation"])
    del statistics, y
    print("逐笔复核交易、股息、风险、净值及两年期账户", flush=True)
    evaluate = accounts.verify if replay else accounts.evaluate
    ledger = evaluate(score, blend.ARMS, output=folder / "ledgers")
    guard(
        ledger["audit"]["accounts"] == 270
        and len(ledger["accounts"]) == 36
        and len(ledger["windows"]) == 234
        and ledger["audit"]["max_difference_fen"] == 0,
        "账户范围或重放对账有误",
    )
    comparison = blend.report(fallback, ledger, cfg)
    print("逐一隔离 41 项增量贡献，复算三种费用情形和联合区间", flush=True)
    increments = contribution.calculate(folder, data, cat, stats, ledger, replay)
    print("独立重算全部评分，核对缺值退回的股票、周数和原排名", flush=True)
    checks, weights = usage.audit(
        data,
        cat,
        cfg["mix"],
        score,
        fallback,
        pd.read_parquet(folder / "increment_scores.parquet"),
        pd.read_parquet(folder / "increment_coverage.parquet"),
    )
    storage.table(folder / "usage.parquet", checks, replay)
    result = {
        "id": cfg["id"],
        "arms": blend.ARMS,
        "catalog": cat,
        "origin": info,
        "audit": ledger["audit"],
        "statistics": stats,
        "portfolios": comparison,
        "increments": increments,
        "weights": weights,
        "diagnostics": sensitivity,
        "promotion": False,
    }
    storage.document(folder / SUMMARY.name, result, replay)
    return result


def done():
    return storage.confirm(HERE, receipts())


def run(*, verify=False, deep=False):
    safeguard.verify_inputs()
    design.lock()
    guard(
        available(),
        "尚缺完整五分钟或融资档案，运行 alpha status 查看进度。不会用部分数据出正式结果。",
    )
    if not training.RECORD.is_file() and not (verify or HERE.exists()):
        training.run()
    replay = verify or HERE.exists()
    sources = receipts()
    if replay:
        storage.confirm(HERE, sources)
    with nullcontext(HERE) if replay else storage.publish(HERE) as folder:
        result = calculate(folder, replay=replay, deep=deep)
        guard(sources == receipts(), "计算期间输入或实现改变")
        safeguard.verify_inputs()
        if not replay:
            storage.seal(folder, sources)
    storage.confirm(HERE, sources)
    return result


def status(result):
    tests = result["statistics"]["passed"]
    accounts_passed = result["portfolios"]["passed"]
    print(
        f"历史筛查通过 {len(tests)}/{len(result['catalog'])} · {', '.join(tests) or '暂无'}"
    )
    print(
        f"成本与回撤门槛通过 {len(accounts_passed)}/5 · {', '.join(accounts_passed) or '暂无'}"
    )
    audit = result["audit"]
    print(
        f"{audit['accounts']} 个历史账户 · {audit['orders']:,} 条订单 · 最大对账误差 {audit['max_difference_fen']} 分"
    )
    extra = result["increments"]
    print(
        f"单项增量检验共 {extra['audit']['accounts']} 个历史账户，联合证据通过 {len(extra['passed'])}/41"
    )
    print("历史筛查与独立观察均没有模拟委托写入权限。")
