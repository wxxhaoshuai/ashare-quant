"""Apply frozen filters before joining outcomes. Contrasts use paired calendar blocks."""

from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from statistics import fmean

import numpy as np

from growth.design import load
from quality import ARMS, SCOPES, STRENGTH, plan
from quality.market import verify_window
from quality.reading import checked_reads
from quality.snapshot import archived, record_path
from reconcile import checked
from surprise.database import query
from surprise.study import aggregate, paired_dates

PAIRS = ("BA", "CB", "CD", "DA")


def select(row, context):
    ai = row["strength"] == "H"
    state_ok = rank_ok = False
    if context:
        x = context
        lag = (date.fromisoformat(row["date"]) - date.fromisoformat(x["signal"])).days
        checked(
            x["event_key"] == row["key"]
            and x["industry_date"] < x["signal"]
            and 0 < lag <= 14,
            "周信号或行业版本日期异常",
        )
        checked(x["state"] in ("偏强", "震荡", "偏弱", "急跌或深回撤"), "未知市场状态")
        state_ok = x["state"] in ("偏强", "震荡")
        rank = x["industry_rank"]
        if rank is not None:
            checked(x["industry"] and 1 <= rank <= x["ranked"], "行业名次异常")
            rank_ok = 2 * rank <= x["ranked"]
    env = state_ok and rank_ok
    flags = {"A": True, "B": ai, "C": ai and env, "D": env}
    # Only explicit point-in-time fields enter the order generator.
    return dict(
        **row,
        context=context,
        state_ok=state_ok,
        rank_ok=rank_ok,
        arms="".join(k for k in ARMS if flags[k]),
    )


def before_returns():
    readings = checked_reads()
    with closing(archived()) as db:
        context = {x["event_key"]: x for x in query(db, "SELECT * FROM event_context")}
    return {s: [select(r, context.get(r["key"])) for r in readings[s]] for s in SCOPES}


def with_outcomes(m, groups):
    as_of = load(record_path())["as_of"]
    with closing(archived()) as db:
        outcomes = {
            (x["event_key"], x["horizon"]): x
            for x in query(db, "SELECT * FROM outcomes")
        }
        finals = {
            x.pop("event_key"): x
            for x in query(
                db,
                "SELECT event_key,date,available,actual,within_range,direction FROM settlements",
            )
        }
        actuals = {
            (x.pop("code"), x["period"]): x
            for x in query(
                db,
                """SELECT code,period,date,known_day,low AS profit FROM financial
                   WHERE kind='actual' AND low=high AND known_day<=?""",
                (as_of,),
            )
        }
    rows = {}
    for scope, events in groups.items():
        rows[scope] = []
        for row in events:
            res = {
                str(h): verify_window(m, row, outcomes[row["key"], h])
                for h in plan()["horizons"]
            }
            settle = finals.get(row["key"])
            if settle:
                checked(
                    row["date"] < settle["date"] <= settle["available"]
                    and int(row["low"] <= settle["actual"] <= row["high"])
                    == settle["within_range"],
                    "后验财报日期或金额异常",
                )
            period = str(int(row["period"][:4]) + 1) + row["period"][4:]
            later = actuals.get((row["code"], period)) if settle else None
            if later:
                current = actuals.get((row["code"], row["period"]))
                checked(
                    current
                    and current["profit"] == settle["actual"]
                    and settle["date"] < later["date"] <= later["known_day"] <= as_of,
                    "下一年同期比较日期不符",
                )
                later = {**later, "higher": later["profit"] > settle["actual"]}
            rows[scope].append(
                dict(**row, windows=res, settlement=settle, next_year=later)
            )
    return rows


def quarter(day):
    return day[:4] + "Q" + str(1 + (int(day[5:7]) - 1) // 3)


def mean(values):
    return round(fmean(values), 10) if values else None


def block_sensitivity(kept, removed, cfg):
    """Resample paired numerator and denominator using the same quarter multiplicities."""
    groups = defaultdict(lambda: [0.0, 0, 0.0, 0])
    for bucket, items in enumerate((kept, removed)):
        for row in items:
            v = groups[quarter(row["entry"])]
            v[2 * bucket] += row["excess"]
            v[2 * bucket + 1] += 1
    keys = sorted(groups)
    n = len(keys)
    active = sum(v[1] > 0 for v in groups.values())
    data = {
        "blocks": n,
        "kept_blocks": active,
        "dropped": {},
        "valid_draws": 0,
        "interval": None,
    }
    if not kept or not removed:
        return data
    arr = np.array([groups[k] for k in keys])

    def differences(v):
        a, b, c, d = v.T
        mask = (b > 0) & (d > 0)
        return a[mask] / b[mask] - (a[mask] + c[mask]) / (b[mask] + d[mask]), mask

    estimates, valid = differences(arr.sum(axis=0) - arr)
    data["dropped"] = {
        k: round(float(x), 10)
        for k, x in zip(np.array(keys)[valid].tolist(), estimates, strict=True)
    }
    # Few or single-cluster series cannot support a convincing interval.
    if min(active, sum(v[3] > 0 for v in groups.values())) >= 5:
        rng = np.random.default_rng(cfg["seed"])
        samples = rng.integers(n, size=(cfg["bootstrap"], n))
        draws, _ = differences(arr[samples].sum(axis=1))
        data["valid_draws"] = len(draws)
        if len(draws) >= cfg["bootstrap"] * 0.95:
            data["interval"] = np.quantile(draws, [0.025, 0.975]).round(10).tolist()
    return data


def contrast(rows, pair, h, cfg):
    arm, base = pair
    grouped = {True: [], False: []}
    for r in rows:
        checked(arm not in r["arms"] or base in r["arms"], "对照组未包含全部子样本")
        w = r["windows"][str(h)]
        if base in r["arms"] and w["excess"] is not None:
            grouped[arm in r["arms"]].append(w)
    good, other = grouped[True], grouped[False]
    change = None
    if good and other:
        change = round(
            fmean(x["excess"] for x in good) - fmean(x["excess"] for x in good + other),
            10,
        )
    return dict(
        delta=change,
        kept=len(good),
        rejected=len(other),
        rejected_mean=mean([w["excess"] for w in other]),
        same_day=paired_dates(good, other),
        **block_sensitivity(good, other, cfg),
    )


def table(rows, h):
    result = {}
    for arm in ARMS:
        chosen = [r for r in rows if arm in r["arms"]]
        returns = [r["windows"][str(h)] for r in chosen]
        valid = [w for w in returns if w["excess"] is not None]
        final = [r["settlement"] for r in chosen if r["settlement"]]
        later = [r["next_year"] for r in chosen if r["next_year"]]
        result[arm] = dict(
            **aggregate(returns),
            missing=dict(Counter(w["reason"] for w in returns if w["reason"])),
            issuers=len({r["code"] for r in chosen}),
            positive=sum(w["excess"] > 0 for w in valid),
            realized=len(final),
            within=sum(x["within_range"] for x in final),
            confirmed=sum(x["direction"] == "above" for x in final),
            comparable=len(later),
            higher=sum(x["higher"] for x in later),
        )
    return result


def analyze(rows):
    cfg = plan()
    main = cfg["hold"]

    def entry(row):
        return row["windows"][str(main)]["entry"]

    periods = {
        "2021–2024": [r for r in rows if entry(r) < "2025-01-01"],
        "2025–2026": [r for r in rows if entry(r) >= "2025-01-01"],
    }
    years = {
        y: [r for r in rows if entry(r).startswith(y)]
        for y in sorted({entry(r)[:4] for r in rows})
    }
    results = {str(h): table(rows, h) for h in cfg["horizons"]}
    reference = load(record_path())["study"]["summary"]
    for s in reference:
        if s["mode"] == rows[0]["mode"] and s["direction"] == "above":
            observed = results[str(s["horizon"])]["A"]
            checked(
                all(
                    observed[k] == v
                    for k, v in s.items()
                    if k not in ("mode", "horizon", "direction")
                ),
                "基线无法对齐第五阶段",
            )
    return {
        "n": len(rows),
        "n_issuers": len({r["code"] for r in rows}),
        "levels": {key: sum(r["strength"] == key for r in rows) for key in STRENGTH},
        "week_missing": sum(not r["context"] for r in rows),
        "rank_missing": sum(
            not (r["context"] or {}).get("industry_rank") for r in rows
        ),
        "negative_low": sum(r["low"] < 0 for r in rows),
        "horizons": results,
        "periods": {s: table(sub, main) for s, sub in {**periods, **years}.items()},
        "contrasts": {
            str(h): {pair: contrast(rows, pair, h, cfg) for pair in PAIRS}
            for h in cfg["horizons"]
        },
    }
