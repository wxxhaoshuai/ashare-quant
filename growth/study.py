"""Versioned, resumable offline study. There is no order submission or reserved-data mode."""

import hashlib
import json
import platform
import tempfile
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from evaluation import check_lock
from growth import HERE, OUT, cashout, cushion, peaks
from growth.analysis import evaluate
from growth.audit import control_replay, temporal_audit, validate_campaign, verify_files
from growth.controls import (
    RECEIPT,
    check_scores,
    compare_independent,
    independently_run,
)
from growth.design import RECORD, design, load
from growth.inputs import MANIFEST, assemble, market, verify_snapshot
from growth.model import compute, read_scores
from growth.trade import write_campaign
from ingest import ROOT, SHANGHAI, sha, write_json
from reconcile import checked

INDEX = OUT / "completed.json"
SOURCE = [
    "__init__.py",
    "inputs.py",
    "model.py",
    "goals.py",
    "trade.py",
    "audit.py",
    "analysis.py",
    "design.py",
    "collect.py",
    "controls.py",
    "cushion.py",
    "cashout.py",
    "risk.py",
    "peaks.py",
    "sizing.py",
    "index.py",
    "exits.py",
    "study.py",
]


def now():
    return datetime.now(SHANGHAI).isoformat(timespec="seconds")


def signature():
    check_lock()
    paths = [
        MANIFEST,
        RECORD,
        RECEIPT,
        cushion.RECEIPT,
        cushion.DETAIL,
        cashout.RECEIPT,
        cashout.DETAIL,
        peaks.RECEIPT,
        peaks.DETAIL,
        ROOT / "reserved.py",
        ROOT / "ingest.py",
        ROOT / "grow.py",
        ROOT / "requirements.txt",
        *(HERE / p for p in SOURCE),
    ]
    data = dict(
        files={str(p.relative_to(ROOT)): sha(p) for p in paths},
        python=platform.python_version(),
        versions={k: version(k) for k in ["lightgbm", "numpy", "pandas", "pyarrow", "duckdb"]},
    )
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(), data


def campaigns(plan):
    """Keep the original study and the later exposure diagnostic in separate directories."""
    for bucket, arms in cashout.comparisons(plan).items():
        for arm in arms:
            for mode in plan["scenarios"]:
                yield bucket, arm, mode


def hashes(folder, plan):
    files = [
        folder / k
        for k in (
            "scoring.json",
            "scores.parquet",
            "training_outcomes.parquet",
            "checks.json",
            "research.json",
        )
    ]
    for bucket, arm, mode in campaigns(plan):
        f = folder / bucket / arm["id"] / mode
        verify_files(f)
        files.extend([f / "outcomes.json", f / "audit.json"])
    return {str(p.relative_to(folder)): sha(p) for p in files}


def completed():
    plan = design()
    verify_snapshot()
    key, inputs = signature()
    locked = load(INDEX)
    checked(key == locked["id"] and inputs == locked["inputs"], "original research inputs changed")
    folder = OUT / key[:20]
    checked(hashes(folder, plan) == locked["files"], "research output modified")
    checks = load(folder / "checks.json")
    checked(
        checks["accounts"] == 1998
        and checks["totals"]["max_difference_fen"] == 0
        and checks["cushion"]["accounts"] == 666
        and checks["cushion"]["totals"]["max_difference_fen"] == 0
        and checks["peaks"]["accounts"] == 666
        and checks["peaks"]["totals"]["max_difference_fen"] == 0,
        "study not fully reconciled",
    )
    return folder, load(folder / "research.json"), checks


def validate(m, z, plan, folder):
    control = control_replay(m, z, plan)
    timing = temporal_audit(m, z, folder)
    totals = {"accounts": Counter(), "cushion": Counter(), "peaks": Counter()}
    count = Counter()
    for bucket, arm, scenario in campaigns(plan):
        key = arm["id"]
        loc = folder / bucket / key / scenario
        totals[bucket].update(validate_campaign(m, plan, arm, scenario, loc))
        count[bucket] += len(load(loc / "audit.json")["accounts"])
        if scenario == plan["scenarios"][-1]:
            print(f"逐笔核验 {key} · {bucket} 已复核 {count[bucket]} 个账户", flush=True)
    for bucket, n in [("accounts", 9), ("cushion", 3), ("peaks", 3)]:
        checked(
            count[bucket] == n * len(plan["scenarios"]) * 74
            and totals[bucket]["max_difference_fen"] == 0,
            "incomplete campaign",
        )
    return dict(
        control=control,
        timing=timing,
        accounts=count["accounts"],
        totals=dict(totals["accounts"]),
        cushion=dict(accounts=count["cushion"], totals=dict(totals["cushion"])),
        peaks=dict(accounts=count["peaks"], totals=dict(totals["peaks"])),
        independent_scores=check_scores(m, z, plan),
        independent_accounts=compare_independent(folder),
    )


def calculate(folder, save_models=True, resume=True):
    plan = design()
    m = market()
    if not resume or not (folder / "scoring.json").exists():
        compute(m, folder, keep_models=save_models)
    z = read_scores(m, folder, models=save_models)
    control_replay(m, z, plan)
    check_scores(m, z, plan)
    for bucket, arm, scenario in campaigns(plan):
        dest = folder / bucket / arm["id"] / scenario
        if resume and (dest / "outcomes.json").is_file():
            verify_files(dest)
        else:
            write_campaign(m, plan, z, arm, scenario, dest)
        print("已模拟", arm["id"], scenario, "· 1 个连续账户和 73 个从现金起步的账户", flush=True)
    checks = validate(m, z, plan, folder)
    result = evaluate(m, z, plan, folder)
    write_json(folder / "checks.json", checks)
    write_json(folder / "research.json", result)
    return result, checks


def run():
    if INDEX.exists():
        return completed()
    assemble()
    if not RECEIPT.is_file():
        independently_run()
    key, info = signature()
    work = OUT / key[:20]
    status = work / "started.json"
    if not status.exists():
        write_json(status, dict(id=key, inputs=info, started=now()))
    checked(
        load(status)["id"] == key and load(status)["inputs"] == info, "inconsistent trial registration"
    )
    calculate(work)
    checked(signature() == (key, info), "code changed while the study was running")
    write_json(
        INDEX,
        dict(
            id=key,
            inputs=info,
            files=hashes(work, design()),
            started=load(status)["started"],
            completed=now(),
        ),
    )
    return completed()


def verify():
    folder, original, checks = completed()
    m = market()
    z = read_scores(m, folder)
    plan = design()
    checked(validate(m, z, plan, folder) == checks, "saved ledger audit changed")
    checked(evaluate(m, z, plan, folder) == original, "changed growth metrics")
    print("二期核验通过", checks["totals"], "追加诊断", checks["cushion"])
    return folder, original, checks


def replay():
    folder, original, checks = completed()
    with tempfile.TemporaryDirectory(prefix="growth-replay-", dir=OUT) as root:
        other = Path(root)
        result, again = calculate(other, save_models=False, resume=False)
        checked(result == original and checks == again, "replayed outcomes do not match")
        checked(
            hashes(folder, design()) == hashes(other, design()), "rebuilt ledgers or scores changed"
        )
    write_json(
        OUT / "reproduction.json",
        dict(
            id=load(INDEX)["id"],
            clock=now(),
            matches=True,
            accounts=checks["accounts"],
            cushion_accounts=checks["cushion"]["accounts"],
            peak_accounts=checks["peaks"]["accounts"],
            fits=load(folder / "scoring.json")["model_fits"],
        ),
    )
    print("隔离目录中的重新训练、预测、账本和指标与原结果完全一致")
    return folder, original, checks


def status():
    folder, study, checks = completed()
    print("二期 · 24 个月翻倍，最大回撤不超过 25% · 仅历史研究")
    print(f"{checks['accounts']} 个账户 · 账差 {checks['totals']['max_difference_fen']} 分 · {folder}")
    for spec in design()["strategies"]:
        q = study["results"][spec["id"]]["standard"]
        s = q["summary"]
        open_dd = study["open_risk"][spec["id"]]["standard"]["marks"]["full"]["drawdown"]
        print(
            f"{spec['name']} · 收盘达标 {s['hits']}/73 · 不重叠 {s['fixed_hits']}/4 · "
            f"两年中位收益 {s['median']:.2%} · 连续收盘回撤 {q['full']['drawdown']:.2%} · 含开盘 {open_dd:.2%}"
        )
    print("三种情形都跨期复现", study["execution_robust"] or "无", "· 未启用实盘")
    print(
        "追加回撤减仓诊断 · 独立记账",
        checks["cushion"]["accounts"] + checks["peaks"]["accounts"],
        "个账户",
    )
    for spec in [*cushion.arms(design()), *peaks.arms(design())]:
        q = study["cushion"]["results"][spec["id"]]["standard"]
        open_dd = study["open_risk"][spec["id"]]["standard"]["marks"]["full"]["drawdown"]
        v = study["open_risk"][spec["id"]]["standard"]["exit_test"]
        print(
            f"{spec['name']} · 收盘达标 {q['summary']['hits']}/73 · 两年中位收益 {q['summary']['median']:.2%} · 连续收盘回撤 {q['full']['drawdown']:.2%} · 含开盘 {open_dd:.2%} · 退出后含开盘达标 {len(v['hits'])}/73"
        )
