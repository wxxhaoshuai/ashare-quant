"""Check potential inconsistencies at three possible troughs of the pre-specified primary continuous account."""

import signal
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from growth import minutes, peaks
from growth.collect import checked_file
from growth.design import design, load
from growth.goals import calendar_trials
from growth.inputs import market
from growth.model import read_scores
from growth.study import completed
from growth.trade import prepare, simulate
from ingest import DATA, bs, checkpoint, connect, request, sha, write_json
from reconcile import checked
from rotation import OUT, PLAN, intraday
from rotation.factors import weeks
from rotation.study import read

DAYS = ["2023-10-24", "2023-10-30", "2023-10-31"]
BASE = [
    "sh.601229",
    "sz.003816",
    "sh.601985",
    "sh.601088",
    "sh.601898",
    "sh.600104",
    "sh.601688",
    "sh.600837",
]
CODES = {
    d: sorted(
        BASE + (["sh.600741", "sh.601838"] if i == 0 else ["sz.000338", "sh.601328"])
    )
    for i, d in enumerate(DAYS)
}
STORE = DATA / "rotation" / "trough"
DEST = OUT / "trough.json"


def tasks():
    for c in sorted(set().union(*CODES.values())):
        days = [d for d in DAYS if c in CODES[d]]
        yield c, days[0], days[-1]


def fetch():
    connect()
    try:
        for c, start, end in tasks():
            path = STORE / f"{c}.parquet"
            checkpoint(
                path,
                lambda c=c, start=start, end=end: request(
                    bs.query_history_k_data_plus,
                    c,
                    minutes.COLS,
                    start,
                    end,
                    frequency="5",
                    adjustflag="3",
                ),
            )
            print(c, len(pd.read_parquet(checked_file(path))), flush=True)
    finally:
        signal.alarm(15)
        bs.logout()
        signal.alarm(0)


def tape(p):
    data = defaultdict(dict)
    sources = {}
    for code, start, end in tasks():
        path = checked_file(STORE / f"{code}.parquet")
        frame = pd.read_parquet(path)
        checked(
            frame.code.eq(code).all()
            and frame.adjustflag.eq("3").all()
            and frame.date.between(start, end).all()
            and not frame.time.duplicated().any(),
            "unrecognized five-minute data",
        )
        sources[code] = sha(path)
        for day in DAYS:
            if code not in CODES[day]:
                continue
            t, j = p.t[day], p.j[code]
            part = frame[frame.date == day]
            expected = [day.replace("-", "") + s[8:] for s in minutes.times()]
            checked(expected == part.time.tolist(), "incomplete trough session")
            raw = part[minutes.OHLC].astype(float).to_numpy() * 100
            checked(
                np.isfinite(raw).all()
                and np.all(np.abs(raw.round() - raw) < 1e-6)
                and (raw > 0).all(),
                "invalid minute values",
            )
            op, high, low, close = raw.round().astype(np.int64).T
            opening = int(p.o[t, j])
            checked(
                (high >= np.maximum(op, close)).all()
                and (low <= np.minimum(op, close)).all(),
                "bad intraday high or low",
            )
            data[day][code] = {
                "code": code,
                "day": day,
                "high_delta_fen": int(max(opening, high.max()) - p.h[t, j]),
                "low_delta_fen": int(min(opening, low.min()) - p.low[t, j]),
                "close_delta_fen": int(close[-1] - p.c[t, j]),
                "volume_delta": int(part.volume.astype(float).sum() - p.volume[t, j]),
                "auction_delta_fen": int(op[0] - opening),
            }
    return data, sources


def diagnose(book, panel, peak, candles, original):
    from growth.risk import checkpoints

    orders = defaultdict(int)
    holdings = defaultdict(dict)
    for event in book["orders"]:
        orders[event["date"]] += sum(
            event[x] for x in ("impact", "commission", "transfer", "stamp")
        )
    for item in book["holdings"]:
        holdings[item["date"]][item["code"]] = item["shares"]
    initial = original["start_fen"]
    dates, net, close, upper, lower, fees = [], [], [], [], [], []
    for r in book["nav"]:
        d = r["date"]
        i = panel.t[d]
        positions = holdings[d]
        settled = r["cash"] + r["receivable"]

        def mark(field, positions=positions, settled=settled, i=i):
            return settled + sum(
                int(field[i, panel.j[c]]) * n for c, n in positions.items()
            )

        dates.append(d)
        net.append(mark(panel.o))
        fees.append(orders[d])
        close.append(mark(panel.c))
        upper.append(max(mark(panel.h), net[-1] + fees[-1]))
        lower.append(mark(panel.low))
        checked(close[-1] == r["equity"], "unreconciled closing position")
    raw = checkpoints(
        initial, original["anchor"], dates, net, close, upper, lower, fees
    )
    checked(raw == original["risk"], "inconsistent daily reconstruction")
    peaks = np.maximum.accumulate([initial, *upper])
    i = dates.index(minutes.DAY)
    peaks[i + 1 :] = np.maximum.accumulate(
        [max(peaks[i], peak["refined_peak_bound_fen"]), *upper[i + 1 :]]
    )
    candidates = [
        d for idx, d in enumerate(dates) if peaks[idx + 1] * 3 > 4 * lower[idx]
    ]
    checked(candidates == DAYS, "incomplete trough coverage")
    series = []
    for day in candidates:
        checked(
            sorted(holdings[day]) == sorted(candles[day]) == CODES[day],
            "incomplete trough basket",
        )
        series.extend(candles[day].values())
    # No cherry picking. Keep daily bounds when the minute feed disagrees.
    return {
        "days": candidates,
        "pairs": len(series),
        "price_conflicts": sum(
            any(s[k + "_delta_fen"] for k in ("high", "low", "close")) for s in series
        ),
        "volume_conflicts": sum(bool(s["volume_delta"]) for s in series),
        "records": series,
        "applied": False,
        "upper": peak["upper"],
    }


def run(verify=False):
    study = read()
    peak = intraday.check(study)["results"]["standard"]
    m = market()
    z = read_scores(m, completed()[0])
    _, adjusted = weeks(m, z, load(PLAN))
    plan = design()
    arm = next(a for a in peaks.arms(plan) if a["id"] == minutes.KEY)
    original = study["result"][minutes.KEY]["standard"]["rotation"]
    book = simulate(
        m,
        prepare(m, adjusted, arm),
        plan,
        arm,
        "standard",
        calendar_trials(m.days, plan)[0],
        goal_exit=False,
    )
    checked(
        original["path"][1:] == [x["equity"] for x in book["nav"]],
        "continuous NAV mismatch",
    )
    candles, sources = tape(m.panel)
    value = diagnose(book, m.panel, peak, candles, original["full"])
    row = {
        "sources": sources,
        "peak": sha(intraday.DEST),
        "source": sha(Path(__file__)),
        "result": value,
    }
    if verify:
        checked(row == load(DEST), "trough revaluation mismatch")
    else:
        write_json(DEST, row)
    print({k: v for k, v in value.items() if k != "records"})


def check():
    if not DEST.exists():
        return None
    rec = load(DEST)
    checked(
        rec["peak"] == sha(intraday.DEST)
        and rec["source"] == sha(Path(__file__))
        and rec["sources"]
        == {c: sha(checked_file(STORE / f"{c}.parquet")) for c, _, _ in tasks()}
        and rec["result"]["days"] == DAYS,
        "outdated trough review",
    )
    return rec["result"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "run", "verify"))
    a = parser.parse_args()
    if a.action == "fetch":
        fetch()
    else:
        run(a.action == "verify")
