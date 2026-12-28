"""Full evidence rebuild and an immutable, local assessment separate from the signal."""

import pandas as pd

from adapt import (
    ARMS,
    BOOKS,
    CHECK,
    DESIGN,
    HERE,
    PANEL,
    PLAN,
    ROOT,
    check,
    evidence,
    ledger_review,
    lock,
)
from alpha import replay, storage
from alpha.common import guard, read, sha


def inputs():
    paths = [
        HERE / (x + ".py") for x in ("assess", "check", "evidence", "ledger_review")
    ]
    return {
        **lock.verified(),
        "assessment": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        "hypothesis": sha(DESIGN),
        "post_selection": True,
    }


def done():
    return storage.confirm(CHECK, inputs())


def run(*, verify=False):
    rec = inputs()
    repeat = verify or CHECK.exists()
    with replay.snapshot(CHECK, rec) if repeat else storage.publish(CHECK) as out:
        print("重新计算已到期周收益及自适应分数", flush=True)
        clock = check.audit(
            *(
                pd.read_parquet(PANEL / (x + ".parquet"))
                for x in ("raw", "targets", "scored")
            )
        )
        guard(
            clock["labels"] == 146239 and clock["scores"] == clock["caps"] == 1758468,
            "时钟审计不全",
        )
        print("从未复权股价、每笔成交及分红独立核算账目和风险", flush=True)
        sql = ledger_review.audit()
        book = read(BOOKS / "summary.json")
        guard(
            book["inputs"]["arms"] == ARMS
            and book["audit"]["accounts"] == sql["accounts"]
            and sql["max_money_error_fen"] == 0
            and sql["max_drawdown_error"] < 1e-12,
            "账户审计不符",
        )
        print("按实际持有区间拆分行情贡献，复核本轮全部46列相对收益", flush=True)
        result, frames = evidence.results(book)
        for name, table in frames.items():
            storage.table(out / (name + ".parquet"), table, repeat)
        result.update(
            {
                "plan": read(PLAN)["id"],
                "score_audit": clock,
                "ledger": sql,
                "fees": 3,
                "controls": book["audit"]["matched_controls"],
                "tables": book["audit"]["matched_tables"],
                "locked": read(PANEL / "complete.json")["created"],
            }
        )
        storage.document(out / "summary.json", result, repeat)
        guard(rec == inputs(), "评估期间档案变化")
        if not repeat:
            storage.seal(out, rec)
    done()
    return read(CHECK / "summary.json")
