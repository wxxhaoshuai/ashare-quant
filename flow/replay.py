"""Full isolated replay. All seven estimates and 1,575 ledgers must match."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from flow import OUT
from flow.archive import review, run
from growth.design import load
from ingest import sha, write_json
from reconcile import checked


def rebuild():
    original, first = review()
    with TemporaryDirectory(prefix="flow-reproduction-") as temporary:
        stage = Path(temporary)
        z, books = run(stage)
        pd.testing.assert_frame_equal(original, z, check_exact=True)
        checked(books == first, "重放账户汇总不一致")
        checks = load(OUT / "completed.json")
        checked(
            load(stage / "completed.json") == checks,
            "复算模型、评分或账本未按原始字节重现",
        )
        fits = load(stage / "fits.json")
        proof = {
            "inputs": sha(OUT / "completed.json"),
            "predictions": len(z) * 7,
            "weeks": fits["weeks"],
            "models": len(fits["models"]),
            "accounts": checks["accounts"],
            "ledger_tables": len(list((stage / "ledgers").glob("*/*/*/*.parquet"))),
            "max_error_fen": 0,
        }
    write_json(OUT / "reproduction.json", proof)
    print("隔离重训及账户重建一致", proof)
    return proof


def rebuild_corrections():
    """Replay the exploratory accounts against the same sealed base scores."""
    from shutil import copyfile

    from flow.residual import read as residual_read
    from flow.residual import run as residual_run

    z, _ = review()
    original, accounts = residual_read()
    with TemporaryDirectory(prefix="flow-correction-reproduction-") as temporary:
        stage = Path(temporary)
        copyfile(OUT / "fits.json", stage / "fits.json")
        fresh, books = residual_run(z, stage)
        pd.testing.assert_frame_equal(original, fresh, check_exact=True)
        receipt = OUT / "residual/complete.json"
        checked(
            books == accounts
            and load(stage / "residual/complete.json") == load(receipt),
            "补充试验的系数、评分或账户未能重现",
        )
        proof = {
            "inputs": sha(receipt),
            "predictions": len(original) * 2,
            "accounts": sum(
                row["audit"]["accounts"]
                for sample in books.values()
                for arm in sample.values()
                for row in arm.values()
            ),
            "ledger_tables": len(
                list((stage / "residual/ledgers").glob("*/*/*/*.parquet"))
            ),
            "max_error_fen": max(
                row["audit"]["max_difference_fen"]
                for sample in books.values()
                for arm in sample.values()
                for row in arm.values()
            ),
        }
    write_json(OUT / "correction_reproduction.json", proof)
    print("两组补充试验隔离重现", proof)
    return proof
