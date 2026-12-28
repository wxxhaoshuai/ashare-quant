"""Read one exchange-traded benchmark only. Strictly exclude the previous holdout."""

import argparse
import json
import signal
from datetime import datetime
from decimal import Decimal

import pandas as pd

from ingest import DATA, RAW, ROOT, SHANGHAI, bs, connect, fetch_action, fetch_bars, sha
from paper import immutable
from reconcile import checked
from universe import calendar

SPEC = ROOT / "etf_experiment.json"
PLAN = json.loads(SPEC.read_bytes())
FOLDER = DATA / "etf_dev"
CODE = PLAN["ticker"]
START, END = PLAN["history_start"], PLAN["end"]
FILE = RAW / "bars" / f"{CODE}_{START}_{END}.parquet"
INDEX = RAW / "indices" / "sh.000300_2014-01-01_2026-12-11.parquet"


def read_raw(path):
    info = json.loads(path.with_suffix(".json").read_bytes())
    checked(info["sha256"] == sha(path), f"changed source {path}")
    return pd.read_parquet(path)


def fetch():
    checked(
        END == "2024-12-31" and START == "2014-01-01" and CODE == "sh.510300",
        "diagnostic must stay in development",
    )
    marker = FOLDER / "protocol.json"
    if not marker.exists():
        immutable(
            marker,
            dict(
                spec=sha(SPEC),
                frozen=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
                underlying=sha(ROOT / "experiment.json"),
                after_review=sha(ROOT / "artifacts/reserved-completed.json"),
            ),
        )
    checked(json.loads(marker.read_bytes())["spec"] == sha(SPEC), "changed research question")
    connect()
    try:
        fetch_bars(CODE, START, END)
        for year in range(2015, 2025):
            fetch_action(CODE, str(year))
    finally:
        signal.alarm(15)
        bs.logout()
        signal.alarm(0)


def prices():
    checked(END == "2024-12-31", "ETF research must remain in development")
    meta = json.loads((FOLDER / "protocol.json").read_bytes())
    checked(
        meta["spec"] == sha(SPEC)
        and meta["underlying"] == sha(ROOT / "experiment.json")
        and meta["after_review"] == sha(ROOT / "artifacts/reserved-completed.json"),
        "changed diagnostic setup",
    )
    df = read_raw(FILE).set_index("date")
    days = [d for d in calendar() if START <= d <= END]
    checked(
        df.index.tolist() == days and df.code.eq(CODE).all() and df.adjustflag.eq("3").all(),
        "wrong ETF keys or dates",
    )
    for k in ["open", "high", "low", "close", "preclose"]:
        price = df[k].map(lambda v: Decimal(v) * 1000)
        checked((price == price.astype("int64")).all() and price.min() > 0, "invalid ETF tick")
        df[k] = price.astype("int64")
    checked(
        (df.high >= df[["open", "close"]].max(axis=1)).all()
        and (df.low <= df[["open", "close"]].min(axis=1)).all(),
        "invalid ETF prices",
    )
    checked(df.tradestatus.eq("1").all() and df.isST.eq("0").all(), "review ETF halt")
    df["amount"] = pd.to_numeric(df.amount)
    df["volume"] = pd.to_numeric(df.volume)
    checked((df.amount > 0).all() and (df.volume > 0).all(), "bad liquidity")
    vwap = df.amount * 1000 / df.volume
    checked(((vwap >= df.low - 1) & (vwap <= df.high + 1)).all(), "wrong volume or price units")
    idx = read_raw(INDEX).set_index("date").loc[START:END]
    checked(idx.index.equals(df.index) and idx.code.eq("sh.000300").all(), "incomplete index")
    df["index_close"] = pd.to_numeric(idx.close)
    checked((df.index_close > 0).all(), "invalid index")
    return df


def references(df):
    prior = df.close.shift()
    return {
        d: int(prior[d] - df.at[d, "preclose"])
        for d in df.index[1:]
        if d >= "2015-01-01" and prior[d] != df.at[d, "preclose"]
    }


# Independent, manually checked reference. Each value is the cash per unit, in mills.
# https://fund.stockstar.com/funds/f10/fundfh_510300.html
# https://basic.10jqka.com.cn/510300/bonus.html
REFERENCE = {
    "2015-01-20": (35, "2015-01-23"),
    "2016-01-20": (51, "2016-01-25"),
    "2017-01-23": (55, "2017-01-26"),
    "2018-01-23": (46, "2018-01-26"),
    "2019-01-16": (59, "2019-01-21"),
    "2019-12-11": (62, "2019-12-16"),
    "2021-01-18": (72, "2021-01-21"),
    "2022-01-19": (75, "2022-01-24"),
    "2023-01-16": (64, "2023-01-19"),
    "2024-01-18": (69, "2024-01-23"),
}


def actions(df):
    payouts = {}
    for year in range(2015, 2025):
        source = read_raw(RAW / "actions" / f"{CODE}_{year}.parquet")
        for row in source.itertuples():
            ex = row.dividOperateDate
            checked(
                row.code == CODE
                and ex in REFERENCE
                and row.dividRegistDate == df.index[df.index.get_loc(ex) - 1],
                "missing or conflicting fund record date",
            )
            # For this ETF the populated vendor column is the after-tax distribution.
            per = Decimal(row.dividCashPsAfterTax) * 1000
            checked(
                (per, row.dividPayDate) == REFERENCE[ex]
                and row.dividPayDate in df.index
                and row.dividPlanDate <= row.dividRegistDate
                and not Decimal(row.dividStocksPs or "0")
                and not Decimal(row.dividReserveToStockPs or "0"),
                "fund payment mismatch",
            )
            payouts[ex] = (int(per), row.dividPayDate)
    checked(
        payouts == REFERENCE and references(df) == {k: v[0] for k, v in payouts.items()},
        "distribution coverage / ex-price mismatch",
    )
    return payouts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    if p.parse_args().fetch:
        fetch()
    df = prices()
    print("Dates", df.index.min(), df.index.max(), len(df), "changes in mills", references(df))
    print("verified distributions", len(actions(df)))
