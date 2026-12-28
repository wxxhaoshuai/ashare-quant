"""Build the growth snapshot. Only committed, reconciled development histories can be used."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal

import numpy as np
import pandas as pd

from assemble import read_files
from corporate import apply_corrections, normalize
from features import Market, Panel
from growth import CACHE, HERE, LAST
from growth.collect import checked_file, gaps, jobs, path
from growth.design import RECORD, design, load
from growth.exits import EXTRA, exit_events, exit_file, extensions
from ingest import DATA, RAW, ROOT, sha, write_json
from ledger import Action
from reconcile import checked
from universe import calendar

VALUES = ["turn", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]
CORRECTIONS = HERE / "corrections.json"
MANIFEST = CACHE / "manifest.json"


def check_values(f, frame, outdates):
    checked(
        f.adjustflag.eq("3").all() and f.tradestatus.isin(["0", "1"]).all(),
        "adjustment basis or status changed",
    )
    checked(not f.duplicated(["code", "date"]).any(), "duplicate valuation row")
    marker = f.date.eq(f.code.map(outdates)) & f.tradestatus.eq("0")
    f = f.loc[~marker].sort_values(["code", "date"], ignore_index=True)
    frame = frame.sort_values(["code", "date"], ignore_index=True)
    checked(f[["code", "date"]].equals(frame[["code", "date"]]), "quote/valuation date mismatch")
    prices = pd.to_numeric(f.close).to_numpy() * 100
    checked(
        (np.abs(prices - frame.close.to_numpy()) < 1e-6).all(),
        "valuation close disagrees with raw close",
    )
    checked(f.tradestatus.eq("1").equals(frame.tradestatus), "valuation trading status mismatch")
    z = f[["code", "date"]].copy()
    for col in VALUES:
        vals = pd.to_numeric(f[col].replace("", np.nan), errors="raise").astype(float)
        checked(not np.isinf(vals).any(), f"infinite {col}")
        if col == "turn":
            checked((vals.dropna() >= 0).all(), "negative turnover")
        z[col] = vals.where(frame.tradestatus)
    active = z.loc[frame.tradestatus, VALUES]
    info = dict(
        rows=len(f),
        codes=f.code.nunique(),
        markers=int(marker.sum()),
        active_rows=len(active),
        missing=active.isna().sum().to_dict(),
        zeros=active.eq(0).sum().to_dict(),
        close_differences=0,
        status_differences=0,
    )
    return z, info


def read_values(paths, frame):
    out = pd.read_parquet(RAW / "basic.parquet").set_index("code").outDate
    f = read_files(paths)
    return check_values(f, frame.loc[frame.code.isin(f.code.unique())], out)


def review_actions(frame, ext, sources, rules, days):
    gap = pd.concat([gaps(frame), exit_events(ext)], ignore_index=True)
    pairs = set(zip(gap.code, gap.date, strict=True))
    files = {p.stem for p in sources}
    missing = sorted({f"{code}_{d[:4]}" for code, d in pairs} - files)
    raw = read_files(sources).to_dict("records")
    bad = [r for r in raw if r["dividOperateDate"] and r["dividOperateDate"] > LAST]
    checked(not bad, "unexpected distribution beyond cutoff")
    spans = {code: (a, b) for code, a, b in EXTRA}

    def allowed(code, day):
        return "2017-01-01" <= day <= "2020-12-31" or (
            code in spans and spans[code][0] <= day <= spans[code][1]
        )

    raw = [r for r in raw if allowed(r["code"], r["dividOperateDate"])]
    items, rights, used = apply_corrections(raw, rules, days, pairs)
    groups = defaultdict(list)
    for r in items:
        groups[r["code"], r["dividOperateDate"]].append(r)
    events = {}
    errors = []
    prior = dict(zip(days[1:], days[:-1], strict=True))
    for key, group in sorted(groups.items()):
        try:
            (ev,) = normalize(group)
            checked(prior[ev.ex] == ev.register, f"record date {ev.register}")
            checked(allowed(ev.code, ev.ex), f"unexpected action on {ev.ex}")
            events[key] = ev
        except (ValueError, KeyError, ArithmeticError) as exc:
            errors.append(dict(kind="conflict", code=key[0], day=key[1], detail=str(exc)))
    for code, d, price, prev in gap.itertuples(index=False, name=None):
        key = code, d
        if key in rights or f"{code}_{d[:4]}" not in files:
            continue
        if key not in events:
            if key not in groups:
                errors.append(dict(kind="missing", code=code, day=d, change_fen=prev - price))
            continue
        ev = events[key]
        discrepancy = round(float(price * (1 + ev.gift + ev.split) + ev.cash * 100 - prev), 4)
        if abs(discrepancy) > 1.5 and key not in used:
            errors.append(
                dict(
                    kind="residual",
                    code=code,
                    day=d,
                    cash=str(ev.cash),
                    gift=str(ev.gift),
                    split=str(ev.split),
                    error_fen=discrepancy,
                )
            )
    info = dict(
        issuer_years=len(files),
        reference_changes=len(pairs),
        early_changes=int((gap.date < "2021-01-01").sum()),
        exit_changes=int((gap.date >= "2021-01-01").sum()),
        source_rows=len(raw),
        normalized=len(events),
        rights_not_subscribed=len(rights),
        corrections=len(used),
        missing_files=len(missing),
        issues=errors,
    )
    return events, info


def source_paths(mode):
    files = [path(mode, j) for j in jobs(mode)]
    present = [checked_file(p) for p in files if p.is_file() and p.with_suffix(".json").is_file()]
    return present, len(files) - len(present)


def bars():
    return pd.read_parquet(DATA / "dev/bars.parquet")


def historical_sectors(paths):
    out = {}
    for f in paths:
        d = f.stem
        z = pd.read_parquet(f)
        checked(
            z.updateDate.nunique() == 1
            and "" < z.updateDate.max() <= d
            and not z.code.duplicated().any(),
            f"bad industry date {d}",
        )
        out[d] = dict(zip(z.code, z.industry, strict=True))
    return out


def assemble(partial=False):
    design()
    base = bars()
    ext = extensions()
    ap, na = source_paths("actions")
    extra = [
        checked_file(f)
        for f in (CACHE / "exits").glob("*_????.parquet")
        if f.stem not in {p.stem for p in ap}
    ]
    sp, ns = source_paths("sectors")
    vp, nv = source_paths("values")
    rules = load(CORRECTIONS)
    events, ai = review_actions(base, ext, ap + extra, rules, [d for d in calendar() if d <= LAST])
    report = dict(
        actions=ai,
        sectors=len(historical_sectors(sp)),
        missing_industries=ns,
        missing_values=nv,
        missing_actions=na,
        exit_marks=len(ext),
    )
    if vp:
        vals, report["values"] = read_values(vp, base)
    write_json(CACHE / "review.json", report)
    print({**report, "actions": {**ai, "issues": len(ai["issues"])}}, flush=True)
    if partial:
        return
    checked(
        na == ns == nv == ai["missing_files"] == 0 and not ai["issues"],
        "review data/growth/review.json",
    )
    checked(
        len(vals) == len(base) and ai["corrections"] == len(rules), "unused correction or missing data"
    )
    idx = checked_file(CACHE / "benchmarks.parquet")
    imeta = load(idx.with_suffix(".json"))
    indices = [CACHE / "indices" / s for s in imeta["sources"]]
    checked(all(sha(p) == imeta["sources"][p.name]["sha256"] for p in indices), "CSI history changed")
    inputs = [
        *ap,
        *sp,
        *vp,
        *extra,
        *indices,
        idx,
        idx.with_suffix(".json"),
        *(exit_file(c) for c, *_ in EXTRA),
        CORRECTIONS,
        HERE / "merger.json",
        RECORD,
        DATA / "dev/manifest.json",
        DATA / "dev_bars.json",
        DATA / "dev/features.parquet",
        DATA / "dev/labels.parquet",
    ]
    fingerprints = {str(p.relative_to(ROOT)): sha(p) for p in sorted(inputs)}
    if MANIFEST.exists():
        old = verify_snapshot()
        checked(
            old["inputs"] == fingerprints and old["summary"] == report,
            "candidate input snapshot changed",
        )
        return
    vpath = CACHE / "values.parquet"
    apath = CACHE / "actions.json"
    vals.to_parquet(vpath, index=False, compression="zstd")

    def event_dict(e):
        return {k: str(v) if isinstance(v, Decimal) else v for k, v in asdict(e).items()}

    write_json(apath, [event_dict(e) for e in events.values()])
    write_json(
        MANIFEST,
        dict(
            inputs=fingerprints,
            summary=report,
            outputs={str(p.relative_to(ROOT)): sha(p) for p in [apath, vpath]},
        ),
    )


def verify_snapshot():
    design()
    meta = load(MANIFEST)
    for name, digest in {**meta["inputs"], **meta["outputs"]}.items():
        checked(sha(ROOT / name) == digest, f"growth snapshot changed: {name}")
    return meta


def price_history():
    """Complete price, industry and benchmark panels, with v1 dividends from 2021 only."""
    m = Market()
    checked(m.last == LAST and m.days[-1] == LAST, "only original development dates are allowed")
    idx = pd.read_parquet(checked_file(CACHE / "benchmarks.parquet"))
    checked(
        idx.index.tolist() == [d for d in m.days if d >= "2016-01-01"], "wrong growth benchmark span"
    )
    m.index = idx
    m.trend = (idx["000300"] >= idx["000300"].rolling(120).mean()).to_dict()
    m.sectors.update(historical_sectors([checked_file(path("sectors", j)) for j in jobs("sectors")]))
    m.panel = Panel(pd.concat([bars(), extensions()], ignore_index=True), m.days)
    return m


def add_distribution(m, event):
    previous = [e for e in m.actions[event.ex] if e.code == event.code]
    checked(not previous or previous == [event], f"dividend conflict with v1: {event.code} {event.ex}")
    if not previous:
        m.actions[event.ex].append(event)


def market():
    verify_snapshot()
    m = price_history()
    for e in load(CACHE / "actions.json"):
        checked("2017-01-01" <= e["ex"] <= LAST, "unexpected additional dividend")
        for col in ["cash", "gift", "split"]:
            e[col] = Decimal(e[col])
        add_distribution(m, Action(**e))
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="store_true")
    assemble(parser.parse_args().review)
