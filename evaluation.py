"""Locked research evaluation. A failed development gate leaves the reserved period untouched."""

import argparse
import hashlib
import json
import platform
from datetime import datetime
from importlib.metadata import version

from backtest import SCENARIOS, audit_files, load_scores, simulate
from features import CONFIG, Market
from ingest import ROOT, SHANGHAI, sha, write_json
from metrics import account_metrics, benchmark_metrics, gate, information_coefficients
from reconcile import checked
from signals import load_features

OUT = ROOT / "artifacts"
SOURCE_FILES = [
    "experiment.json",
    "features.py",
    "signals.py",
    "backtest.py",
    "ledger.py",
    "reconcile.py",
    "metrics.py",
    "evaluation.py",
    "universe.py",
    "membership.py",
    "corporate.py",
    "assemble.py",
]
LOCK = OUT / "frozen.json"


def logic():
    return {k: sha(ROOT / k) for k in SOURCE_FILES}


def choose(results, cfg, segments):
    checks = {name: gate(r, cfg, segments) for name, r in results.items() if name != "equal"}
    qualified = sorted(k for k, reasons in checks.items() if not reasons)
    winner = max(
        qualified,
        key=lambda n: min(results[n]["standard"][p]["annual_excess"] for p in segments),
        default=None,
    )
    return checks, winner


def check_lock():
    checked(LOCK.exists(), "reserved research is disabled without an eligible development candidate")
    lock = json.loads(LOCK.read_bytes())
    checked(lock["logic"] == logic(), "frozen code changed")
    original = ROOT / lock["file"]
    checked(sha(original) == lock["hash"], "development results changed")
    dev = json.loads(original.read_bytes())
    checks, winner = choose(dev["results"], json.loads(CONFIG.read_bytes()), ["validation", "test"])
    checked(
        winner and winner == lock["winner"] == dev["candidate"] and not checks[winner], "gate failed"
    )
    return lock


def freeze(file):
    data = json.loads(file.read_bytes())
    checked(data["phase"] == "dev" and data["logic"] == logic(), "not current development results")
    _, winner = choose(data["results"], json.loads(CONFIG.read_bytes()), ["validation", "test"])
    checked(winner is not None and data["candidate"] == winner, "no qualifying strategy")
    info = dict(
        winner=winner,
        file=str(file.relative_to(ROOT)),
        hash=sha(file),
        logic=logic(),
        snapshot=data["snapshot"],
        time=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
    )
    with LOCK.open("x") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return check_lock()


def windows(cfg, reserved):
    if reserved:
        a, b = cfg["reserved"]
        names = dict(reserved=(a, b))
    else:
        a, b = cfg["validation"][0], cfg["development_test"][1]
        names = dict(validation=cfg["validation"], test=cfg["development_test"], all=(a, b))
    for year in range(int(a[:4]), int(b[:4]) + 1):
        names[str(year)] = (max(f"{year}-01-01", a), min(f"{year}-12-31", b))
    return names, a, b


def run(reserved=False):
    lock = check_lock() if reserved else None
    m = Market("all" if reserved else "dev")
    cfg = m.cfg
    scores = load_scores(m)
    _, _, labels = load_features(m)
    phase = "reserved" if reserved else "dev"
    fingerprint = hashlib.sha256(
        json.dumps([m.key, logic(), sha(m.path / "scores.parquet")], sort_keys=True).encode()
    ).hexdigest()
    folder = OUT / f"{phase}-{fingerprint[:16]}"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "evaluation.json"
    if dest.exists():
        print("using evaluated snapshot", dest)
        return dest
    if reserved:
        marker = OUT / "reserved-started.json"
        if marker.exists():
            prior = json.loads(marker.read_bytes())
            checked(prior["fingerprint"] == fingerprint, "a different holdout was already submitted")
        else:
            write_json(marker, dict(fingerprint=fingerprint, candidate=lock["winner"], lock=sha(LOCK)))
    periods, a, b = windows(cfg, reserved)
    bench = benchmark_metrics(m.index, periods, cfg["benchmark"])
    ic = information_coefficients(scores, labels, m.days)
    ic.to_parquet(folder / "rank_ic.parquet", index=False)
    results = {}
    names = ["equal", lock["winner"]] if reserved else list(cfg["strategies"])
    for name in names:
        results[name] = {}
        for scenario in SCENARIOS:
            destdir = simulate(m, scores, name, scenario, folder, start=a, end=b)
            stats = account_metrics(destdir, cfg, m.index, periods, ic)
            results[name][scenario] = stats
            print(
                name,
                scenario,
                "balanced",
                stats[next(iter(periods))]["days"],
                "days in first segment",
                flush=True,
            )
    checks, winner = choose(results, cfg, ["reserved"] if reserved else ["validation", "test"])
    meta = dict(
        phase=phase,
        snapshot=m.manifest["snapshot"],
        logic=logic(),
        run_id=fingerprint,
        clock=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        versions={
            k: version(k) for k in ["baostock", "lightgbm", "numpy", "pandas", "pyarrow", "duckdb"]
        },
        python=platform.python_version(),
        benchmark=bench,
        periods=periods,
        results=results,
        failures=checks,
        candidate=winner,
        config=cfg,
        score_sha256=sha(m.path / "scores.parquet"),
    )
    write_json(dest, meta)
    write_json(OUT / f"{phase}-latest.json", dict(file=str(dest.relative_to(ROOT)), sha256=sha(dest)))
    if reserved:
        write_json(OUT / "reserved-completed.json", dict(run=fingerprint, sha256=sha(dest)))
    print(dest)
    return dest


def latest(reserved=False):
    hit = json.loads((OUT / ("reserved-latest.json" if reserved else "dev-latest.json")).read_bytes())
    filename = ROOT / hit["file"]
    checked(sha(filename) == hit["sha256"], "evaluation record modified")
    return filename


def audit(reserved=False):
    file = latest(reserved)
    results = json.loads(file.read_bytes())
    m = Market("all" if reserved else "dev")
    checked(
        m.manifest["snapshot"] == results["snapshot"] and results["logic"] == logic(),
        "dataset or software changed",
    )
    records = {}
    for name, scenario_map in results["results"].items():
        for scenario in scenario_map:
            records[name + "/" + scenario] = audit_files(m, file.parent / name / scenario)
    write_json(file.parent / "audit.json", records)
    print(
        "Verified",
        len(records),
        "ledgers from disk",
        sum(r["days"] for r in records.values()),
        "account days",
    )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.freeze:
        print(freeze(latest())["winner"])
    elif args.audit:
        audit(args.holdout)
    else:
        run(args.holdout)
