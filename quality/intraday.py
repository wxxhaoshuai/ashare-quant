"""Audit the one ambiguous baseline drawdown without using intraday bars to trade."""

import re
import signal
from collections import defaultdict

import numpy as np
import pandas as pd

from growth.collect import checked_file
from growth.design import load
from ingest import DATA, ROOT, bs, checkpoint, connect, request, sha
from reconcile import checked

FIELDS = "date,time,code,open,high,low,close,volume,amount,adjustflag"
STORE = DATA / "quality" / "minutes"
DAYS = ("2021-07-23", "2024-02-02", "2024-02-05", "2024-02-06")


def tasks(book):
    by_code = defaultdict(list)
    for row in book["positions"]:
        c, d = row["code"], row["date"]
        if d in DAYS:
            checked(re.fullmatch(r"(sh|sz)\.\d{6}", c), "证券代码不符")
            by_code[c, d[:4]].append(d)
    for (c, y), dates in sorted(
        by_code.items(), key=lambda k: (-int(k[0][1]), k[0][0])
    ):
        yield c, min(dates), max(dates), STORE / y / (c + ".parquet")


def fetch():
    from quality.build import CHECKS, RESULT

    checked(sha(RESULT) == load(CHECKS)["result"], "原账本有变化")
    book = load(RESULT)["groups"]["statistical"]["accounts"]["1"]["A"]
    jobs = list(tasks(book))
    checked(len(jobs) == 40, "历史持仓数有变化")
    connect()
    try:
        for i, (c, a, b, p) in enumerate(jobs, 1):
            checkpoint(
                p,
                lambda c=c, a=a, b=b: request(
                    bs.query_history_k_data_plus,
                    c,
                    FIELDS,
                    a,
                    b,
                    frequency="5",
                    adjustflag="3",
                ),
            )
            print(
                i, len(jobs), c, a, b, len(pd.read_parquet(checked_file(p))), flush=True
            )
    finally:
        signal.alarm(15)
        bs.logout()
        signal.alarm(0)


def clocks(day, minutes):
    starts = ("09:30", "13:01") if minutes == 1 else ("09:35", "13:05")
    counts = (121, 120) if minutes == 1 else (24, 24)
    return pd.date_range(
        day + " " + starts[0], periods=counts[0], freq=f"{minutes}min"
    ).append(
        pd.date_range(day + " " + starts[1], periods=counts[1], freq=f"{minutes}min")
    )


def prices(frame):
    levels = frame[["open", "high", "low", "close"]].astype(float).to_numpy() * 100
    checked(
        np.isfinite(levels).all()
        and (levels > 0).all()
        and (np.abs(levels - levels.round()) < 0.01).all(),
        "分钟报价不在整分价位",
    )
    o, h, l, c = levels.round().astype(np.int64).T
    checked(
        (h >= np.maximum(o, c)).all() and (l <= np.minimum(o, c)).all(),
        "分钟高低价矛盾",
    )
    return o, h, l, c


def five_minute_check(m, book):
    report = {d: {} for d in DAYS}
    inputs = {}
    held = {(x["date"], x["code"]) for x in book["positions"]}
    p = m.panel
    for code, start, end, path in tasks(book):
        checked_file(path)
        inputs.update(
            {
                str(q.relative_to(ROOT)): sha(q)
                for q in (path, path.with_suffix(".json"))
            }
        )
        frame = pd.read_parquet(path)
        checked(
            frame.date.between(start, end).all()
            and not frame.time.duplicated().any()
            and frame.code.eq(code).all()
            and frame.adjustflag.eq("3").all(),
            "五分钟证券或时间不符",
        )
        for d in DAYS:
            if not start <= d <= end or (d, code) not in held:
                continue
            sub = frame[frame.date == d]
            expected = [v.strftime("%Y%m%d%H%M%S") + "000" for v in clocks(d, 5)]
            checked(sub.time.tolist() == expected, "五分钟时间不完整")
            o, h, l, c = prices(sub)
            i, j = p.t[d], p.j[code]
            op = int(p.o[i, j])
            # The opening auction precedes the first 5-minute bar on some sessions.
            report[d][code] = {
                "first": int(o[0] - op),
                "high": int(max(h.max(), op) - p.h[i, j]),
                "low": int(min(l.min(), op) - p.low[i, j]),
                "close": int(c[-1] - p.c[i, j]),
                "volume": int(sub.volume.astype(float).sum() - p.volume[i, j]),
            }
    summaries = []
    for d, rows in report.items():
        checked(
            rows and len(rows) == sum(x["date"] == d for x in book["positions"]),
            "缺少五分钟对照",
        )
        summaries.append(
            {
                "date": d,
                "count": len(rows),
                "price_conflicts": sum(
                    any(r[k] for k in ("high", "low", "close")) for r in rows.values()
                ),
                "volume_conflicts": sum(r["volume"] != 0 for r in rows.values()),
            }
        )
    return {"inputs": inputs, "audit": report, "dates": summaries}


def one_minute_check(m, book):
    from quality import minute_source as src

    day = src.DAY
    p = m.panel
    by = {x["code"]: x["shares"] for x in book["positions"] if x["date"] == day}
    ticks = clocks(day, 1)
    nav = next(x for x in book["nav"] if x["date"] == day)
    money = nav["cash"] + nav["receivable"]
    value = np.full(len(ticks), money, dtype=np.int64)
    records = {}
    raw = {}
    diff = {}
    for code in src.codes(book):
        dest = checked_file(src.STORE / f"{code}.parquet")
        meta = load(dest.with_suffix(".json"))
        checked(
            meta["code"] == code
            and meta["date"] == day
            and meta["version"] == src.VERSION
            and meta["url"] == src.url(code),
            "跨来源分钟记录不匹配",
        )
        records.update(
            {
                str(q.relative_to(ROOT)): sha(q)
                for q in (dest, dest.with_suffix(".json"))
            }
        )
        frame = pd.read_parquet(dest)
        checked(
            frame.columns.tolist() == src.FIELDS
            and frame.symbol.eq(code[3:]).all()
            and frame.exchange.eq(code[:2].upper()).all()
            and pd.DatetimeIndex(frame.timestamp).as_unit("ns").equals(ticks)
            and pd.api.types.is_integer_dtype(frame.volume)
            and frame.volume.ge(0).all(),
            "一分钟行情缺失或错位",
        )
        o, h, l, c = prices(frame)
        i, j = p.t[day], p.j[code]
        delta = {
            "open": int(o[0] - p.o[i, j]),
            "high": int(h.max() - p.h[i, j]),
            "low": int(l.min() - p.low[i, j]),
            "close": int(c[-1] - p.c[i, j]),
            "volume": int(frame.volume.sum() - p.volume[i, j]),
        }
        diff[code] = delta
        value += by[code] * c
        raw[code] = (c, frame.volume.to_numpy())
    conflicts = {k: v for k, v in diff.items() if any(v.values())}
    if conflicts:
        return {
            "date": day,
            "inputs": records,
            "conflicts": conflicts,
            "count": len(diff),
            "verified": False,
        }
    peak = book["summary"]["risk"]
    checked(
        value[-1] == nav["equity"] and peak["peak"][0] < day <= peak["trough"][0],
        "五期核对日期或收盘不一致",
    )
    high = peak["high_fen"]
    levels = (high - value) / high
    lowest = int(value.argmin())
    components = [
        {
            "code": code,
            "shares": by[code],
            "price_fen": int(prices[lowest]),
            "value_fen": int(by[code] * prices[lowest]),
            "volume": int(volume[lowest]),
        }
        for code, (prices, volume) in raw.items()
    ]
    checked(
        all(r["volume"] > 0 for r in components)
        and money + sum(r["value_fen"] for r in components) == int(value[lowest]),
        "低点有无成交持仓或逐只股票加总异常",
    )
    breach = np.flatnonzero(4 * (high - value) > high)
    clock = ticks.strftime("%H:%M").tolist()
    bound = max(peak["drawdown"], float(levels[lowest]))
    checked(bound <= peak["upper"] + 1e-12, "抽样低点突破日线上界")
    return {
        "date": day,
        "count": len(diff),
        "inputs": records,
        "conflicts": conflicts,
        "verified": True,
        "components": components,
        "time": clock,
        "equity": value.tolist(),
        "net_cash_fen": money,
        "close_fen": nav["equity"],
        "peak_day": peak["peak"],
        "peak_fen": high,
        "low_fen": int(value[lowest]),
        "low_time": clock[lowest],
        "first_seen": clock[int(breach[0])] if len(breach) else None,
        "beyond": len(breach),
        "lower": bound,
        "upper": peak["upper"],
        "source": src.CARD,
        "version": src.VERSION,
    }


def sensitivity(m, book):
    return {"five": five_minute_check(m, book), "one": one_minute_check(m, book)}


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch", action="store_true", required=True)
    cli.parse_args()
    fetch()
