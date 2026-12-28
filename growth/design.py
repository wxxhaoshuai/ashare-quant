"""Register the question and comparison set separately from derived scores and results."""

import json
from datetime import datetime

from evaluation import check_lock
from growth import FIRST, HERE, LAST, OUT
from ingest import DATA, ROOT, SHANGHAI, sha, write_json
from reconcile import checked

PLAN = HERE / "plan.json"
RECORD = OUT / "registration.json"


def load(path):
    return json.loads(path.read_bytes())


def design(register=False):
    cfg = load(PLAN)
    old = load(ROOT / "experiment.json")
    checked(
        (cfg["first"], cfg["last"]) == (FIRST, LAST) and LAST < old["reserved"][0],
        "research dates must precede the previously used reserve",
    )
    checked(
        cfg["capital_cny"] == old["capital_cny"]
        and cfg["goal"] == {"months": 24, "multiple": 2, "max_drawdown": 0.25},
        "investment objective changed",
    )
    keys = [r["id"] for r in cfg["strategies"]]
    checked(
        len(keys) == len(set(keys)) and set(cfg["scenarios"]) == {"standard", "double", "prefunded"},
        "invalid experiment arms",
    )
    inputs = [
        PLAN,
        ROOT / "experiment.json",
        ROOT / "artifacts/frozen.json",
        DATA / "dev/manifest.json",
        DATA / "dev/features.json",
    ]
    frozen = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    if register:
        check_lock()
        if RECORD.exists():
            raise FileExistsError("already registered")
        write_json(
            RECORD,
            dict(
                created=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
                scope=cfg["scope"],
                hashes=frozen,
                plan=cfg,
            ),
        )
    r = load(RECORD)
    checked(r["hashes"] == frozen and r["plan"] == cfg, "registered plan or original data changed")
    return cfg


if __name__ == "__main__":
    print(design(register=True)["version"], sha(RECORD))
