"""Manual public-data observation. Independent from return paths, no live trading capability."""

import signal
from datetime import date, datetime, timedelta

import pandas as pd

from assemble import checked_bars
from features import Panel
from fetch_notices import LATEST, fetch
from freshness import now
from growth.design import load
from growth.tape import STORE as DAILY
from growth.tape import before_cutoff, latest_daily, review
from ingest import (
    DATA,
    FIELDS,
    ROOT,
    SHANGHAI,
    STOCK_FIELDS,
    bs,
    connect,
    request,
    sha,
    write_json,
)
from paper import immutable
from probe import members, sessions
from reconcile import checked
from regime import REPORTS, RULES
from regime.state import indicators
from universe import identifier

STORE = DATA / "regime_forward"
WATCH = REPORTS / "regime_watch.json"
FIELDS_LIST = STOCK_FIELDS.split(",")


def window(cal, day):
    a, b = map(date.fromisoformat, [cal.calendar_date.min(), cal.calendar_date.max()])
    ds = sessions(cal.to_dict("records"), a, b)
    checked(day in ds, "采集日必须为交易日")
    i = ds.index(day)
    checked(i >= 120 and i + 1 < len(ds), "缺少121日历史或下个交易日")
    return ds[i - 120 : i + 1], ds[i + 1]


def cutoff(day, next_day, arrival):
    dt = datetime.fromisoformat(arrival)
    checked(dt.tzinfo is not None, "missing arrival timezone")
    dt = dt.astimezone(SHANGHAI)
    d = date.fromisoformat(day)
    later = date.fromisoformat(next_day)
    checked(d == dt.date() and dt.hour >= 15 and d < later, "invalid observation clock")
    reasons = []
    if d.isocalendar()[:2] == later.isocalendar()[:2]:
        reasons.append("本周尚未收盘")
    if not before_cutoff(arrival):
        reasons.append("晚于 20:00 截止时间")
    return reasons


def dual_list(folder, day):
    codes, vintage = members(pd.read_parquet(folder / "members.parquet").to_dict("records"), day)
    f = pd.read_excel(folder / "official.xls", dtype=str)
    checked(
        len(f) == 300
        and set(f.iloc[:, 0]) == {day.replace("-", "")}
        and set(f.iloc[:, 1]) == {"000300"}
        and {identifier(x) for x in f.iloc[:, 4]} == codes,
        "官方与供应商成分不符或陈旧",
    )
    return codes, vintage


def expected_dates(days, ipo):
    checked(date.fromisoformat(ipo).isoformat() == ipo and ipo <= days[-1], "invalid listing date")
    return [d for d in days if d >= ipo]


def listings(codes):
    path = DATA / "raw/basic.parquet"
    checked(sha(path) == load(path.with_suffix(".json"))["sha256"], "listing dates changed")
    table = pd.read_parquet(path)
    result = {}
    for c in sorted(codes):
        record = table.loc[table.code == c]
        if record.empty:
            record = request(bs.query_stock_basic, code=c)
        checked(len(record) == 1 and record.iloc[0].code == c, "invalid security record")
        result[c] = record.iloc[0].ipoDate
    return result


def assess(days, codes, bars, index, spec, ipo):
    """Compute from a rolling panel with membership explicitly pinned at its last day."""
    checked(
        len(days) == 121 and sorted(set(days)) == days and len(codes) == 300,
        "wrong time span or membership",
    )
    checked(
        set(ipo) == codes
        and not bars.duplicated(["date", "code"]).any()
        and set(bars.code) == codes
        and set(bars.date) == set(days)
        and all(
            part.date.tolist() == expected_dates(days, ipo[c]) for c, part in bars.groupby("code")
        ),
        "incomplete member history",
    )
    checked(
        index.date.tolist() == days and set(index.code) == {"sh.000300"}, "missing index record"
    )
    levels = pd.to_numeric(index.close).round(2).to_numpy()
    ref = DATA / "benchmarks_all.parquet"
    checked(
        sha(ref) == load(DATA / "all/manifest.json")["inputs"]["data/benchmarks_all.parquet"],
        "modified benchmark",
    )
    prices = pd.read_parquet(ref)["000300"].reindex(days)
    checked(((prices - levels).abs().dropna() <= 0.011).all(), "overlapping index prices disagree")
    cfg = load(ROOT / "experiment.json")
    p = Panel(bars, days)
    ids = p.eligible(len(days) - 1, sorted(codes), cfg)
    checked(all(ipo[c] <= days[0] for c in p.codes[ids]), "short history entered breadth")
    obs = indicators(levels[-120:], p.c[-60:, ids] * p.factor[-60:, ids], spec)
    return {"signal": days[-1], **obs}


def verify(folder):
    r = load(folder / "receipt.json")
    day = r["session"]
    checked(
        folder.parent.name == day
        and r["rules"] == sha(RULES)
        and r["settings"] == sha(ROOT / "experiment.json")
        and r["started"] <= r["received"]
        and r["started"][:10] == day,
        "wrong date or rules",
    )
    checked(
        set(r["files"])
        == {"official.xls", "members.parquet", "calendar.parquet", "bars.parquet", "index.parquet"}
        and all(sha(folder / k) == digest for k, digest in r["files"].items()),
        "changed observation",
    )
    days, after = window(pd.read_parquet(folder / "calendar.parquet"), day)
    codes, vintage = dual_list(folder, day)
    bars = pd.read_parquet(folder / "bars.parquet")
    index = pd.read_parquet(folder / "index.parquet")
    result = assess(days, codes, bars, index, load(RULES), r["listings"])
    reasons = cutoff(day, after, r["received"])
    return {
        "session": day,
        "next": after,
        "updated": vintage,
        "checked": len(codes),
        "first": days[0],
        "rows": len(bars),
        "received": r["received"],
        "reasons": reasons,
        "history_added": r["downloaded"],
        "short_history": sorted(c for c, d in r["listings"].items() if d > days[0]),
        "observation": None if reasons else result,
        "signal_generated": False,
        "broker_enabled": False,
        "receipt": sha(folder / "receipt.json"),
    }


def latest():
    records = sorted(STORE.glob("*/*/receipt.json"))
    if not records:
        return None
    return verify(records[-1].parent)


def most_recent_week(fallback):
    """A newer partial week never displaces the last valid complete week."""
    for file in sorted(STORE.glob("*/*/receipt.json"), reverse=True):
        if file.parent.parent.name <= fallback["signal"]:
            break
        record = verify(file.parent)
        if record["observation"] is not None:
            return {
                **record["observation"],
                "through": record["session"],
                "source": record["receipt"],
                "kind": "manual_week",
                "received": record["received"],
            }
    return fallback


def base():
    records = sorted(STORE.glob("*/*/receipt.json"))
    if records:
        folder = records[-1].parent
        verify(folder)
        return pd.read_parquet(folder / "bars.parquet")
    path = DATA / "all/bars.parquet"
    recorded = load(DATA / "all/manifest.json")
    checked(sha(path) == recorded["outputs"]["data/all/bars.parquet"], "invalid original panel")
    return pd.read_parquet(path)


def day_inputs(folder, day):
    """Use the verified same-session cache if present, without borrowing its timestamp."""
    for p in sorted((DAILY / day).glob("*/receipt.json"), reverse=True):
        if "error" in load(p):
            continue
        info = review(p.parent)
        src = ROOT / info["source_session"]
        (folder / "official.xls").write_bytes((src / "current.xls").read_bytes())
        (folder / "members.parquet").write_bytes((src / "membership.parquet").read_bytes())
        return pd.read_parquet(p.parent / "snapshot.parquet")
    fetch(LATEST, folder / "official.xls")
    request(bs.query_hs300_stocks, date=day).to_parquet(folder / "members.parquet", index=False)
    codes, _ = dual_list(folder, day)
    data = latest_daily(day)
    return data.loc[data.code.isin(codes)]


def pull():
    stamp = now()
    day = stamp.date().isoformat()
    checked(stamp.hour >= 15, "仅在交易日收盘后采集")
    folder = STORE / day / stamp.strftime("%H%M%S%f")
    history = base()
    folder.mkdir(parents=True, exist_ok=False)
    local = DATA / "raw/calendar.parquet"
    checked(
        sha(local) == load(DATA / "all/manifest.json")["inputs"]["data/raw/calendar.parquet"],
        "calendar changed",
    )
    cal = pd.read_parquet(local)
    if day >= cal.calendar_date.max():
        cal = request(
            bs.query_trade_dates,
            (stamp.date() - timedelta(days=250)).isoformat(),
            (stamp.date() + timedelta(days=14)).isoformat(),
        )
    days, _ = window(cal, day)
    cal.to_parquet(folder / "calendar.parquet", index=False)
    daily = day_inputs(folder, day)
    codes, _ = dual_list(folder, day)
    checked(
        len(daily) == 300 and set(daily.code) == codes and set(daily.date) == {day},
        "missing current bar",
    )
    clean = checked_bars(daily[FIELDS_LIST])
    ipo = listings(codes)
    index = request(
        bs.query_history_k_data_plus,
        "sh.000300",
        FIELDS,
        days[0],
        day,
        frequency="d",
        adjustflag="3",
    )
    index.to_parquet(folder / "index.parquet", index=False)
    history = history.loc[history.date.isin(days[:-1]) & history.code.isin(codes)]
    have = history.groupby("code").date.agg(list).to_dict()
    gaps = {c for c in codes if have.get(c, []) != expected_dates(days, ipo[c])[:-1]}
    rows = [history.loc[~history.code.isin(gaps)], clean]
    print(
        f"当日成分双源一致，复用 {len(codes) - len(gaps)} 只，补齐 {len(gaps)} 只的滚动历史",
        flush=True,
    )
    for i, c in enumerate(sorted(gaps), 1):
        raw = request(
            bs.query_history_k_data_plus,
            c,
            STOCK_FIELDS,
            days[0],
            day,
            frequency="d",
            adjustflag="3",
        )
        checked(
            set(raw.code) == {c} and raw.date.tolist() == expected_dates(days, ipo[c]),
            "incomplete history for " + c,
        )
        clean_code = checked_bars(raw)
        compare = [
            "date",
            "code",
            "open",
            "high",
            "low",
            "close",
            "preclose",
            "tradestatus",
            "isST",
        ]
        pd.testing.assert_frame_equal(
            clean_code[compare].tail(1).reset_index(drop=True),
            clean.loc[clean.code == c, compare].reset_index(drop=True),
            check_exact=True,
        )
        rows.append(clean_code.iloc[:-1])
        if i % 25 == 0:
            print("补齐进度", i, "/", len(gaps), flush=True)
    bars = pd.concat(rows, ignore_index=True).sort_values(["code", "date"], ignore_index=True)
    bars.to_parquet(folder / "bars.parquet", index=False)
    finished = now()
    checked(finished.date() == stamp.date(), "采集跨日，无法形成有效快照")
    assess(days, codes, bars, index, load(RULES), ipo)
    immutable(
        folder / "receipt.json",
        {
            "session": day,
            "started": stamp.isoformat(),
            "received": finished.isoformat(),
            "rules": sha(RULES),
            "settings": sha(ROOT / "experiment.json"),
            "downloaded": len(gaps),
            "listings": ipo,
            "files": {p.name: sha(p) for p in folder.iterdir() if p.is_file()},
        },
    )
    return verify(folder)


def observe(fetch_current):
    if fetch_current:
        connected = False
        try:
            connect()
            connected = True
            result = pull()
        finally:
            signal.alarm(0)
            try:
                signal.alarm(10)
                if connected:
                    bs.logout()
            finally:
                signal.alarm(0)
    else:
        result = latest()
    if not result:
        print("没有已完成的独立采集，现有历史不自动代替新观察。")
        return
    write_json(WATCH, result)
    status = "、".join(result["reasons"]) or "完整周末，供观察"
    print(
        result["session"],
        result["checked"],
        "只股票",
        result["rows"],
        "条历史。",
        status,
        "· 不发交易信号",
    )
    if result["observation"]:
        from regime.analysis import note

        print(note(result["observation"]))
