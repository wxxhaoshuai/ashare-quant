"""Descriptive event windows, deliberately isolated from prediction and portfolio code."""

import json
from bisect import bisect_right
from collections import defaultdict
from statistics import fmean, median

import numpy as np
import pandas as pd

from growth.design import load
from growth.exits import extensions
from ingest import DATA, ROOT, THROUGH, sha
from reconcile import checked
from surprise.brokers import design
from surprise.database import insert, query
from universe import calendar, identifier

HORIZONS = (5, 20, 60)


def load_market():
    audits = {}
    for tag in ("dev", "all", "growth"):
        path = DATA / tag / "manifest.json"
        m = load(path)
        audits[str(path.relative_to(ROOT))] = sha(path)
        if tag != "growth":
            checked(
                not m["summary"]["issues"] and not m["summary"]["partial"],
                "行情快照不完整",
            )
        for name, digest in {**m["inputs"], **m["outputs"]}.items():
            if name in {
                "data/universe.json",
                "data/raw/calendar.parquet",
                "data/dev/bars.parquet",
                "data/all/bars.parquet",
                "data/benchmarks_all.parquet",
                "data/growth/benchmarks.parquet",
            } or name.startswith("data/growth/exits/"):
                checked(sha(ROOT / name) == digest, "原有行情存档被改动 " + name)
                audits[name] = digest
    old = pd.read_parquet(DATA / "growth/benchmarks.parquet")["H00300"]
    recent = pd.read_parquet(DATA / "benchmarks_all.parquet")["H00300"]
    overlap = old.index.intersection(recent.index)
    checked(
        len(overlap) > 100 and old.loc[overlap].equals(recent.loc[overlap]),
        "全收益指数交叠部分不一致",
    )
    index = pd.concat([old, recent.loc[recent.index > old.index[-1]]])
    sessions = [d for d in calendar() if "2016-01-01" <= d <= THROUGH]
    checked(
        index.index.tolist() == sessions and (index > 0).all(), "全收益指数缺少交易日"
    )
    fields = ["code", "date", "close", "preclose", "tradestatus"]
    earlier = pd.read_parquet(DATA / "dev/bars.parquet", columns=fields)
    latest = pd.read_parquet(DATA / "all/bars.parquet", columns=fields)
    joined = pd.concat(
        [earlier, extensions()[fields], latest.loc[latest.date > "2024-12-31"]],
        ignore_index=True,
    )
    checked(not joined.duplicated(["date", "code"]).any(), "个股行情日期重复")
    panel = {}
    for code, g in joined.groupby("code", sort=False):
        aligned = g.set_index("date").reindex(sessions)
        panel[code] = (
            aligned.close.to_numpy(float),
            aligned.preclose.to_numpy(float),
            aligned.tradestatus.eq(True).to_numpy(bool),
        )
    return sessions, index.to_numpy(float), panel, audits


def window(sessions, benchmark, bars, notice, horizon):
    pos = bisect_right(sessions, notice)
    end = pos + horizon
    row = {
        "horizon": horizon,
        "entry": sessions[pos] if pos < len(sessions) else None,
        "exit": sessions[end] if end < len(sessions) else None,
        "stock": None,
        "market": None,
        "excess": None,
        "reason": None,
    }
    if end >= len(sessions):
        return {**row, "reason": "观察期未满"}
    if bars is None:
        return {**row, "reason": "缺少证券行情"}
    close, prev, active = bars
    values = close[pos : end + 1]
    prior = prev[pos + 1 : end + 1]
    if (
        not np.isfinite(values).all()
        or not np.isfinite(prior).all()
        or min(values) <= 0
        or min(prior) <= 0
    ):
        return {**row, "reason": "窗口数据不完整"}
    if not active[pos : end + 1].all():
        return {**row, "reason": "窗口内停牌"}
    # Day zero is the CLOSE of the first strictly later trading day. Ratios start after it.
    stock = float(np.prod(values[1:] / prior) - 1)
    market = float(benchmark[end] / benchmark[pos] - 1)
    return {
        **row,
        "stock": round(stock, 10),
        "market": round(market, 10),
        "excess": round(stock - market, 10),
    }


def aggregate(values):
    full = [v for v in values if v["excess"] is not None]
    result = {"eligible": len(values), "n": len(full)}
    if full:
        excess = [v["excess"] for v in full]
        grouped = defaultdict(list)
        for v in full:
            grouped[v["entry"]].append(v["excess"])
        result.update(
            mean=round(fmean(excess), 8),
            median=round(median(excess), 8),
            win=round(sum(z > 0 for z in excess) / len(excess), 6),
            dates=len(grouped),
            date_mean=round(fmean(fmean(z) for z in grouped.values()), 8),
            stock=round(fmean(v["stock"] for v in full), 8),
            market=round(fmean(v["market"] for v in full), 8),
        )
        if len(full) >= 2:
            # Removing either extreme bounds all possible means after omitting
            # one event. This is sensitivity, not a confidence interval.
            ordered = sorted(excess)
            result["omit_min"] = round(fmean(ordered[:-1]), 8)
            result["omit_max"] = round(fmean(ordered[1:]), 8)
    return result


def paired_dates(strong, weak):
    """Average daily differences only where high and low observations coexist."""

    def daily(rows):
        values = defaultdict(list)
        for x in rows:
            if x["excess"] is not None:
                values[x["entry"]].append(x["excess"])
        return values

    high, low = daily(strong), daily(weak)
    shared = sorted(high.keys() & low.keys())
    result = {
        "dates": len(shared),
        "above": sum(len(high[d]) for d in shared),
        "below": sum(len(low[d]) for d in shared),
    }
    if shared:
        differences = [fmean(high[d]) - fmean(low[d]) for d in shared]
        result.update(
            spread=round(fmean(differences), 8),
            positive=sum(x > 0 for x in differences),
        )
    return result


def study(db):
    rule = design()["test"]
    checked(
        rule["horizons"] == list(HORIZONS) and rule["benchmark"] == "H00300",
        "观察口径变化",
    )
    days, idx, panel, audits = load_market()
    scope = query(db, "SELECT * FROM events WHERE member=1 AND eligible=1 ORDER BY key")
    groups = defaultdict(list)
    years = defaultdict(list)

    for ev in scope:
        detail = json.loads(ev["details"])
        series = [(ev["mode"], ev["direction"])]
        if ev["mode"] == "statistical":
            series.append(("seasonal", detail["baseline_direction"]))
        if ev["mode"] == "analyst" and detail["models"]:
            series.append(("verified", ev["direction"]))
        for n in HORIZONS:
            ret = window(days, idx, panel.get(identifier(ev["code"])), ev["date"], n)
            checked(not ret["entry"] or ret["entry"] > ev["date"], "使用了披露当日价格")
            insert(db, "outcomes", dict(event_key=ev["key"], **ret))
            for mode, direction in series:
                groups[mode, direction, n].append(ret)
                years[mode, direction, n, ev["period"][:4]].append(ret)
    db.commit()
    return {
        "first": days[0],
        "through": days[-1],
        "benchmark": "H00300",
        "inputs": audits,
        "paired": [
            dict(
                mode=m,
                horizon=n,
                **paired_dates(
                    groups.get((m, "above", n), ()), groups.get((m, "below", n), ())
                ),
            )
            for m, n in sorted({(m, n) for m, _, n in groups})
        ],
        "summary": [
            dict(mode=m, direction=d, horizon=h, **aggregate(v))
            for (m, d, h), v in sorted(groups.items())
        ],
        "by_year": [
            dict(mode=m, direction=d, horizon=h, year=y, **aggregate(v))
            for (m, d, h, y), v in sorted(years.items())
        ],
    }
