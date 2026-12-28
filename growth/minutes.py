"""Use 5-minute bars only to tighten a conservative valuation bound on one ambiguous peak.

Never a feature or an order input. Each series must match the daily range. This
is not a reconstruction of a synchronised tick-by-tick market.
"""

import argparse
import signal
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from growth.collect import checked_file
from growth.trade import read_account
from ingest import DATA, ROOT, bs, checkpoint, connect, request, sha
from paper import immutable
from reconcile import checked

DAY = "2021-02-18"
KEY = "peaks_leader"
STORE = DATA / "growth_audit" / "minutes" / DAY
REPORT = ROOT / "reports/growth_minutes.json"
CODES = (
    "sh.600036",
    "sh.600309",
    "sh.600436",
    "sh.600660",
    "sh.600763",
    "sh.601100",
    "sz.000001",
    "sz.000568",
    "sz.000786",
    "sz.002493",
)
COLS = "date,time,code,open,high,low,close,volume,amount,adjustflag"
OHLC = ["open", "high", "low", "close"]


def times():
    clocks = [pd.date_range(f"{DAY} {hour}", periods=24, freq="5min") for hour in ["09:35", "13:05"]]
    return [t.strftime("%Y%m%d%H%M%S") + "000" for clock in clocks for t in clock]


def fetch():
    connect()
    try:
        for code in CODES:
            p = STORE / f"{code}.parquet"
            checkpoint(
                p,
                lambda code=code: request(
                    bs.query_history_k_data_plus, code, COLS, DAY, DAY, frequency="5", adjustflag="3"
                ),
            )
            print(code, len(pd.read_parquet(checked_file(p))), flush=True)
    finally:
        signal.alarm(15)
        bs.logout()
        signal.alarm(0)


def prices(frame, code, raw):
    checked(
        frame.date.eq(DAY).all()
        and frame.time.tolist() == times()
        and frame.code.eq(code).all()
        and frame.adjustflag.eq("3").all(),
        "unmatched minute clock",
    )
    values = frame[OHLC].astype(float).to_numpy() * 100
    checked(
        np.isfinite(values).all()
        and (values > 0).all()
        and (np.abs(values - values.round()) < 1e-6).all(),
        "invalid minute quote",
    )
    op, hi, lo, cl = values.round().astype(np.int64).T
    checked(
        (hi >= np.maximum(op, cl)).all() and (lo <= np.minimum(op, cl)).all(),
        "invalid minute high or low",
    )
    # The opening auction can precede the first 5-minute bar. Include it explicitly.
    daily = [int(raw[k]) for k in OHLC]
    found = [daily[0], int(max(daily[0], max(hi))), int(min(daily[0], min(lo))), int(cl[-1])]
    checked(daily == found, f"{code} auction / intraday vs daily OHLC: {found} != {daily}")
    return dict(
        hi=hi,
        lo=lo,
        close=cl,
        open=int(daily[0]),
        first_quote=int(op[0]),
        volume_delta=int(frame.volume.astype(float).sum()) - int(raw["volume"]),
    )


def review():
    base = pd.read_parquet(DATA / "dev/bars.parquet", filters=[("date", "=", DAY)]).set_index("code")
    values, receipts = {}, {}
    for code in CODES:
        p = checked_file(STORE / f"{code}.parquet")
        frame = pd.read_parquet(p)
        x = prices(frame, code, base.loc[code])
        values[code] = x
        receipts[code] = dict(
            rows=len(frame),
            sha256=sha(p),
            volume_delta=x["volume_delta"],
            auction_fen=x["open"],
            first_quote_fen=x["first_quote"],
        )
    return values, receipts


def aggregate(positions, settled, tape):
    series = {k: np.full(48, settled, dtype=np.int64) for k in ["hi", "lo", "close"]}
    for c, n in positions.items():
        checked(n > 0 and c in tape, "uncovered peak position")
        for key, v in series.items():
            v += n * tape[c][key]
    return series


def refine(book, panel, tape, reference, initial):
    """Independent scalar pass over the stored positions including the two opening snapshots."""
    fees = Counter()
    marks = defaultdict(dict)
    for r in book["orders"]:
        fees[r["date"]] += sum(r[k] for k in ("commission", "transfer", "stamp", "impact"))
    for r in book["holdings"]:
        marks[r["date"]][r["code"]] = r["shares"]
    dates, high, low = [], [], []
    observed = [initial]
    refined = [initial]
    for r in book["nav"]:
        day = r["date"]
        t = panel.t[day]
        settled = r["cash"] + r["receivable"]

        def value(matrix, settled=settled, t=t, day=day):
            return settled + sum(n * int(matrix[t, panel.j[c]]) for c, n in marks[day].items())

        net = value(panel.o)
        gross = net + fees[day]
        close = value(panel.c)
        checked(close == r["equity"], "incorrect close mark")
        dates.append(day)
        high.append(max(gross, value(panel.h)))
        low.append(value(panel.low))
        observed.extend([gross, net, close])
        refined.extend([gross, net])
        if day == DAY:
            part = aggregate(marks[day], settled, tape)
            checked(
                int(part["close"][-1]) == close
                and part["hi"].max() <= high[-1]
                and part["lo"].min() >= low[-1],
                "minute aggregate outside daily data",
            )
            refined.extend(part["close"].tolist())
        refined.append(close)

    def dd(v):
        peaks = np.maximum.accumulate(v)
        return float(((peaks - v) / peaks).max())

    def bound(h, low_marks):
        p = np.maximum.accumulate(np.maximum(h, initial))
        return float(((p - low_marks) / p).max())

    old = bound(high, low)
    checked(
        old == reference["upper"] and dd(observed) == reference["drawdown"],
        "independent risk check failed",
    )
    suffix = np.minimum.accumulate(low[::-1])[::-1]
    candidates = [d for d, h, v in zip(dates, high, suffix, strict=True) if 3 * h > 4 * v]
    checked(candidates == [DAY], "different ambiguous peak dates")
    i = dates.index(DAY)
    original_price = high[i]
    # The former day becomes a sequence of bars. Keep pre/post auction marks and all other days.
    pre, post = observed[1 + i * 3 : 3 + i * 3]
    high[i : i + 1] = [pre, *part["hi"].tolist()]
    low[i : i + 1] = [post, *part["lo"].tolist()]
    lower, upper = dd(refined), bound(high, low)
    checked(
        reference["drawdown"] <= lower + 1e-14 and lower <= upper + 1e-14 and upper <= old + 1e-14,
        "risk bound widened",
    )
    return dict(
        candidate_peak_dates=candidates,
        code_count=len(marks[DAY]),
        original_peak_fen=original_price,
        refined_peak_bound_fen=max(pre, int(part["hi"].max())),
        sample_peak_fen=max(pre, int(part["close"].max())),
        lower=lower,
        upper=upper,
        prior_lower=reference["drawdown"],
        prior_upper=old,
        result="越线" if lower > 0.25 else "模型内上界未越线" if upper <= 0.25 else "盘中仍无法确认",
        rows={k: v.tolist() for k, v in part.items()},
    )


def inspect_books(folder, study):
    from growth.inputs import price_history

    tape, receipts = review()
    m = price_history()
    results = {}
    known = set()
    for mode, states in study["open_risk"][KEY].items():
        book = read_account(folder / "peaks" / KEY / mode, names=["nav", "holdings", "orders"])
        known.update(r["code"] for r in book["holdings"] if r["date"] == DAY)
        results[mode] = refine(book, m.panel, tape, states["marks"]["full"], m.cfg["capital_cny"] * 100)
    checked(known == set(tape), "minute tape coverage")
    data = dict(
        id=folder.name,
        source="BaoStock 5 分钟不复权行情",
        day=DAY,
        strategy=KEY,
        times=times(),
        note="只加密原日线回撤区间中可能导致越线的唯一高点日。每五分钟的区间内仍无法确认各股先后次序，其他交易日仍按日线估计。未参与训练、调仓或原试验判定。",
        sources=receipts,
        results=results,
    )
    immutable(REPORT, data)
    for k, r in results.items():
        print(k, r["result"], f"{r['lower']:.4%} 到 {r['upper']:.4%}")
    from growth import intraday

    if intraday.REPORT.exists() or all((intraday.STORE / f"{c}.json").exists() for c in CODES):
        intraday.inspect(folder, m.panel, data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    if opts.fetch:
        fetch()
    if opts.fetch or opts.check:
        _, files = review()
        print(len(files), "stocks", sum(r["rows"] for r in files.values()), "bars")
        print(
            "volume differences", {k: r["volume_delta"] for k, r in files.items() if r["volume_delta"]}
        )
    else:
        from growth.study import completed

        folder, study, _ = completed()
        inspect_books(folder, study)
