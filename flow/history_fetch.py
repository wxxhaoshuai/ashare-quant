"""Collect the dated exchange data once, serially, using the original receipts."""

import argparse

from flow import HERE, OUT
from flow.margin import resources, sessions
from growth.design import load
from ingest import sha, write_json
from reconcile import checked

PLAN = HERE / "history_plan.json"
REG = OUT / "history_plan.json"


def spec():
    sealed = load(REG)
    plan = load(PLAN)
    checked(
        sealed
        == {
            "plan": plan,
            "initial": sha(OUT / "completed.json"),
            "residual": sha(OUT / "residual/complete.json"),
            "credit": sha(HERE / "credit.py"),
            "source": sha(HERE / "margin.py"),
        },
        "历史融资研究登记有变化",
    )
    return plan


def register():
    if not REG.exists():
        write_json(
            REG,
            {
                "plan": load(PLAN),
                "initial": sha(OUT / "completed.json"),
                "residual": sha(OUT / "residual/complete.json"),
                "credit": sha(HERE / "credit.py"),
                "source": sha(HERE / "margin.py"),
            },
        )
    return spec()


def run(fetch=False):
    cfg = spec()
    days = sessions(cfg["from"], cfg["through"])
    checked(len(days) == 491, "交易日区间变化")
    files = resources(days, fetch=fetch)
    print(
        "交易所历史原件",
        len(files),
        "份",
        sum(f["bytes"] for f in files.values()),
        "字节",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    run(args.fetch)
