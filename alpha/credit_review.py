"""Read-only source reconciliation. Diagnostic quotes never become trading inputs."""

import json
from decimal import Decimal

import pandas as pd

from alpha import DATA, ROOT, credit_source, funding, storage
from alpha.common import guard, read, sha

ISSUE = DATA / "quality" / "sz.300957-2024-08-26"
SEAL = "45168cede671b1fe1f915f5bd6c592ac85884033d24ae174dcf1cd9251fd467e"
STOCK = "sz.300957"
DAY = "2024-08-26"


def alternate(raw, bar):
    data = json.loads(raw.decode("gb18030"))
    guard(
        len(data) == 1 and data[0]["status"] == 0 and data[0]["code"] == "cn_300957",
        "辅助行情代码不符",
    )
    quotes = data[0]["hq"]
    guard(
        [r[0] for r in quotes] == ["2024-08-27", DAY, "2024-08-23"], "辅助行情日期不符"
    )
    q = quotes[1]
    for i, col in [(1, "open"), (2, "close"), (5, "low"), (6, "high")]:
        guard(Decimal(q[i]) * 100 == int(bar[col]), "辅助行情价格不符")
    guard(abs(int(q[7]) * 100 - bar.volume) < 100, "辅助行情股数不符")
    value = int(Decimal(q[8]) * 10000)
    guard(abs(value - bar.amount) <= 50, "辅助行情万元单位核对失败")
    return value


def verify_exception():
    guard(sha(ISSUE / "complete.json") == SEAL, "异常核对原件有变化")
    storage.confirm(ISSUE, {"code": STOCK, "session": DAY, "use": "diagnostic_only"})
    record = read(ISSUE / "record.json")
    other = ISSUE / "sohu.json"
    daily = ROOT / "data/dev/bars.parquet"
    workbook = credit_source.RAW / DAY / "sz.xlsx"
    guard(
        record["sha256"] == sha(other)
        and record["bars_file"] == sha(daily)
        and record["workbook"] == read(workbook.with_suffix(".xlsx.meta"))
        and sha(workbook) == record["workbook"]["sha256"],
        "三方原件核验失败",
    )
    margin = credit_source.parser()
    raw = margin.workbook(workbook)
    entries, _ = margin.sz_day(DAY, raw, read(workbook.parent / "sz.json"))
    rows = [r for r in entries if r[1] == STOCK]
    guard(len(rows) == 1, "交易所原表缺少异常股票或重复")
    buy = rows[0][2]
    first, last = credit_source.START, credit_source.STOP
    bars = pd.read_parquet(
        daily,
        columns=[
            "date",
            "code",
            "open",
            "high",
            "low",
            "close",
            "amount",
            "volume",
            "tradestatus",
        ],
        filters=[("date", ">=", first), ("date", "<=", last)],
    )
    credit = pd.read_parquet(credit_source.PRICES, columns=["date", "code", "buy"])
    guard(
        sha(credit_source.PRICES) == read(credit_source.STAMP)["values"],
        "融资表摘要变化",
    )
    joined = bars[bars.tradestatus & (bars.amount > 0)].merge(
        credit, on=["date", "code"], validate="one_to_one"
    )
    bad = joined[joined.buy > joined.amount + 0.5]
    guard(
        len(bad) == 1
        and bad.iloc[0].date == DAY
        and bad.iloc[0].code == STOCK
        and int(bad.iloc[0].buy) == buy,
        "全表融资买入超过成交额的原始交易日发生变化",
    )
    bar = bad.iloc[0]
    return {
        "code": STOCK,
        "date": DAY,
        "buy": buy,
        "turnover": float(bar.amount),
        "alternate": alternate(other.read_bytes(), bar),
        "matched_dates_stocks": len(joined),
        "workbook": record["workbook"]["url"],
        "quote": record["url"],
    }


def review(rows):
    quote = verify_exception()
    frame = rows.loc[rows._credit_first.notna()].copy()
    flags = frame._credit_bad_buy
    actual = frame.loc[flags, ["signal", "code"]]
    expected = frame[
        (frame.code == STOCK)
        & (frame._credit_first <= DAY)
        & (frame._credit_last >= DAY)
    ]
    guard(
        len(actual) == 4
        and actual.equals(expected[["signal", "code"]])
        and frame.loc[flags, list(funding.FUNDING)].isna().all().all(),
        "异常融资数值未被完整隔离",
    )
    guard(
        frame.loc[frame._credit_alert, ["f_balance", "f_joint"]].isna().all().all(),
        "触发余额差异警报的指标被误用",
    )
    quote["excluded"] = actual.signal.tolist()
    frame["market"] = frame.code.str.slice(0, 2)
    frame["gap"] = frame._credit_gaps.gt(0)
    frame["halt"] = frame._credit_halts.gt(0)
    table = (
        frame.groupby(["signal", "epoch", "market"], sort=True)
        .agg(
            包含股票=("code", "size"),
            买入占比可用=("f_fraction", "count"),
            余额变化可观察=("f_balance", "count"),
            缺融资记录=("gap", "sum"),
            缺成交额=("halt", "sum"),
            买入高于成交额=("_credit_bad_buy", "sum"),
            沪市余额差异=("_credit_alert", "sum"),
        )
        .reset_index()
        .rename(columns={"signal": "观察日", "market": "市场", "epoch": "时期"})
    )
    return quote, table
