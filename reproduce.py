"""Retrain the original development trial in a disposable, offline workspace. Never submit the holdout."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from evaluation import OUT, check_lock, latest
from ingest import DATA, ROOT, SHANGHAI, sha, write_json
from reconcile import checked


def copy(path, to):
    dst = to / path.relative_to(ROOT)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dst)


def run(cached=False):
    lock = check_lock()
    source = latest()
    result = json.loads(source.read_bytes())
    manifest = json.loads((DATA / "dev/manifest.json").read_bytes())
    checked(
        manifest["snapshot"] == lock["snapshot"] and sha(source) == lock["hash"], "trial location drift"
    )
    with tempfile.TemporaryDirectory(prefix="dev_replay_", dir=OUT) as temp:
        to = Path(temp)
        for path in list(ROOT.glob("*.py")) + [ROOT / "experiment.json"]:
            copy(path, to)
        for key, checksum in manifest["inputs"].items():
            file = ROOT / key
            checked(sha(file) == checksum, f"original dataset changed {key}")
            copy(file, to)
            if file.suffix == ".parquet" and DATA / "raw" in file.parents:
                copy(file.with_suffix(".json"), to)
        if cached:
            shutil.copytree(DATA / "dev/models", to / "data/dev/models")
        # Only source data used by the development reconstruction are copied. No future evaluation,
        # post-freeze corrections, combined data files, saved features, or combined scores.
        checked(
            not any(
                (to / p).exists()
                for p in [
                    "data/all",
                    "data/dev/scores.parquet",
                    "reserved_adjustments.json",
                    "artifacts/reserved-latest.json",
                ]
            ),
            "replay boundary",
        )
        for command in [
            ("universe.py",),
            ("benchmarks.py",),
            ("assemble.py",),
            ("features.py",),
            ("signals.py",),
            ("evaluation.py",),
            ("evaluation.py", "--audit"),
        ]:
            subprocess.run([sys.executable, "-u", *command], cwd=to, check=True)
        dev = to / "data/dev"
        other = json.loads((to / "artifacts/dev-latest.json").read_bytes())
        new = to / other["file"]
        compared = json.loads(new.read_bytes())
        for k in (
            "snapshot",
            "run_id",
            "score_sha256",
            "config",
            "benchmark",
            "periods",
            "logic",
            "results",
            "candidate",
            "failures",
        ):
            checked(result[k] == compared[k], f"reproduction failed at {k}")
        for table in (
            "features.parquet",
            "labels.parquet",
            "bars.parquet",
            "actions.json",
            "scores.parquet",
        ):
            checked(sha(dev / table) == sha(DATA / "dev" / table), f"file mismatch {table}")
        models = json.loads((dev / "scores.json").read_bytes())
        saved = json.loads((DATA / "dev/scores.json").read_bytes())
        checked(models["fits"] == saved["fits"], "different weekly predictions or models")
        matched = 0
        for name, cases in result["results"].items():
            for case in cases:
                path = source.parent / name / case
                checkpoint = json.loads((path / "reconciliation.json").read_bytes())
                for name_, digest in checkpoint["files"].items():
                    target = path / f"{name_}.parquet"
                    other_file = new.parent / name / case / target.name
                    checked(
                        sha(other_file) == sha(target) == digest, f"ledger mismatch {other_file.name}"
                    )
                    matched += 1
        report = dict(
            status="pass",
            phase="dev",
            model_cache_used=cached,
            weekly_models=len(models["fits"]),
            comparable_tables=matched,
            all_metrics_equal=True,
            snapshot=lock["snapshot"],
            score_sha256=result["score_sha256"],
            time=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            run_id=result["run_id"],
            replay_code=sha(Path(__file__)),
            holdout_resubmitted=False,
        )
        write_json(ROOT / "reports" / ("replay-cached.json" if cached else "replay-clean.json"), report)
        print("Development reproduction", report)
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cached", action="store_true")
    run(p.parse_args().cached)
