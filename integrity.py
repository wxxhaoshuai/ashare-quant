"""Verify existing snapshots, the submission boundary, and reported statistics without rerunning a holdout."""

import argparse
import hashlib
import json
from datetime import datetime

import pandas as pd

from backtest import SCENARIOS, audit_files, load_scores
from evaluation import LOCK, OUT, check_lock, choose, latest, logic, windows
from features import CONFIG, Market
from ingest import DATA, ROOT, sha, write_json
from metrics import account_metrics, benchmark_metrics
from reconcile import checked
from signals import load_features


def read(file):
    return json.loads(file.read_bytes())


def submission():
    lock = check_lock()
    dev = latest(False)
    reserved = latest(True)
    info = read(reserved)
    sent = read(OUT / "reserved-started.json")
    finished = read(OUT / "reserved-completed.json")
    proof = read(OUT / "equivalence.json")
    checked(
        ROOT / lock["file"] == dev and sha(dev) == lock["hash"],
        "current development pointer is not original",
    )
    checked(
        finished["run"] == sent["fingerprint"] == info["run_id"]
        and sha(reserved) == finished["sha256"],
        "wrong holdout result",
    )
    checked(sent["lock"] == proof["lock"] == info["lock_sha"] == sha(LOCK), "replaced lock")
    checked(
        info["extension_sha"] == sha(ROOT / "reserved.py") == proof["sha256"]
        and info["data_adapter_sha"] == sha(ROOT / "reserved_data.py"),
        "holdout code changed",
    )
    checked(
        info["snapshot"] == sent["snapshot"] == read(DATA / "all/manifest.json")["snapshot"],
        "holdout data changed",
    )
    mkey = hashlib.sha256(
        (info["snapshot"] + sha(CONFIG) + sha(ROOT / "features.py")).encode()
    ).hexdigest()
    fingerprint = hashlib.sha256(
        (mkey + sha(LOCK) + proof["sha256"] + info["data_adapter_sha"]).encode()
    ).hexdigest()
    checked(
        fingerprint == info["run_id"] and proof["identical_tables"] == 36 and proof["same_scores"],
        "submission drift",
    )
    checked(
        datetime.fromisoformat(read(dev)["clock"])
        <= datetime.fromisoformat(lock["time"])
        <= datetime.fromisoformat(sent["time"])
        <= datetime.fromisoformat(info["clock"]),
        "submission clock",
    )
    checked(
        lock["winner"] == sent["candidate"] and set(info["results"]) == {lock["winner"], "equal"},
        "unregistered holdout portfolios",
    )
    for r in (read(dev), info):
        reserved_phase = r["phase"] == "reserved"
        windows_expected, _, _ = windows(r["config"], reserved_phase)
        checked(
            r["periods"] == json.loads(json.dumps(windows_expected))
            and r["logic"] == logic()
            and r["config"] == read(CONFIG),
            "wrong trial settings",
        )
        segments = ["reserved"] if reserved_phase else ["validation", "test"]
        failed, winner = choose(r["results"], r["config"], segments)
        checked(r["failures"] == failed and r["candidate"] == winner, "incorrect gate decision")
    return dict(
        locked=lock["winner"],
        eligible=info["candidate"],
        failures=info["failures"],
        submitted=sent["time"],
        evaluated=info["clock"],
        evaluation=sha(reserved),
    )


def verify_phase(held):
    path = latest(held)
    r = read(path)
    m = Market("all" if held else "dev")
    checked(r["snapshot"] == m.manifest["snapshot"] and r["logic"] == logic(), "changed data or logic")
    meta = read(m.path / "scores.json")
    checked(
        sha(m.path / "scores.parquet") == r["score_sha256"] == meta["sha256"] and meta["key"] == m.key,
        "changed score file",
    )
    if held:
        z = pd.read_parquet(m.path / "scores.parquet")
        checked(
            set(z)
            == {"t", "j", "volatility", "medium", "code", "signal", "execute", "industry", "defensive"},
            "unexpected candidate or label in holdout",
        )
        checked(all(item["model"] == "frozen_defensive_rule" for item in meta["fits"]), "wrong rule")
    else:
        load_features(m)
        z = load_scores(m)
        folder = m.path / "models" / meta["version"]
        for fit in meta["fits"]:
            d = fit["signal"]
            checked(
                fit == read(folder / f"{d}.json")
                and sha(folder / f"{d}.txt") == fit["model_sha256"]
                and sha(folder / f"{d}.parquet") == fit["score_sha256"],
                f"changed model {d}",
            )
    checked(
        len(z) == sum(o["eligible"] for o in meta["fits"])
        and not z.duplicated(["signal", "code"]).any(),
        "score count or keys",
    )
    timetable = z.groupby("signal").execute.agg(["size", "nunique", "first"])
    checked(
        len(timetable) == len(meta["fits"]) and (timetable["nunique"] == 1).all(),
        "missing weekly dates",
    )
    for fit in meta["fits"]:
        d = fit["signal"]
        checked(
            fit["execute"] == timetable.at[d, "first"] == m.days[m.panel.t[d] + 1]
            and fit["cutoff"] == d + "T" + m.cfg["cutoff"]
            and fit["eligible"] == timetable.at[d, "size"],
            f"wrong signal dates {d}",
        )
    periods = r["periods"]
    checked(benchmark_metrics(m.index, periods, m.cfg["benchmark"]) == r["benchmark"], "index mismatch")
    ic = pd.read_parquet(path.parent / "rank_ic.parquet")
    ledgers = {}
    for name, cases in r["results"].items():
        checked(set(cases) == set(SCENARIOS), "incomplete scenarios")
        for condition, original in cases.items():
            loc = path.parent / name / condition
            receipt = read(loc / "reconciliation.json")
            checked(
                receipt["strategy"] == name
                and receipt["scenario"] == condition
                and receipt["snapshot"] == r["snapshot"]
                and set(receipt["files"])
                == {"nav", "orders", "holdings", "distributions", "schedule", "targets"},
                "incomplete ledger",
            )
            result = audit_files(m, loc)
            checked(all(receipt[k] == v for k, v in result.items()), "replay disagrees")
            measured = account_metrics(loc, m.cfg, m.index, periods, ic)
            checked(original == measured, f"statistic changed {name} {condition}")
            ledgers[f"{name}/{condition}"] = result
    checked(ledgers == read(path.parent / "audit.json"), "audit did not cover every book")
    return dict(
        accounts=len(ledgers),
        days=sum(o["days"] for o in ledgers.values()),
        sets=len(periods) * len(ledgers),
        orders=sum(o["orders"] for o in ledgers.values()),
        weeks=len(timetable),
        score_rows=len(z),
        snapshot=r["snapshot"],
        result_sha=sha(path),
    )


def verify_all():
    seal = submission()
    dev = verify_phase(False)
    reserved = verify_phase(True)
    result = dict(
        status="pass",
        scope="代码、数据、信号、已存账本和指标一致性。策略资格单列。",
        submission=seal,
        development=dev,
        reserved=reserved,
        account_days=dev["days"] + reserved["days"],
        accounts=dev["accounts"] + reserved["accounts"],
        performance_sets=dev["sets"] + reserved["sets"],
        broker_enabled=False,
    )
    write_json(ROOT / "reports/integrity.json", result)
    print(
        "Verified",
        result["accounts"],
        "account books,",
        result["account_days"],
        "account days,",
        result["performance_sets"],
        "performance summaries. Eligible:",
        seal["eligible"],
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seals", action="store_true")
    if p.parse_args().seals:
        print(submission())
    else:
        verify_all()
