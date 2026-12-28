"""Manual observation of the current day's fields. Isolated from every return calculation."""

import argparse
import signal
from datetime import datetime, time

import numpy as np
import pandas as pd

from assemble import checked_bars
from freshness import now, plan
from growth.design import load
from ingest import DATA, ROOT, SHANGHAI, STOCK_FIELDS, bs, connect, sha, write_json
from paper import immutable
from probe import check_result
from reconcile import checked
from universe import calendar

STORE = DATA / "growth_forward"
COLS = ["turn", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]


def before_cutoff(received):
    stamp = datetime.fromisoformat(received)
    checked(stamp.utcoffset() is not None, "arrival timestamp requires time zone")
    return stamp.astimezone(SHANGHAI).time() <= time(20)


def checked_members(folder, day):
    checked(folder.is_relative_to(DATA / "observations"), "observation outside daily study")
    basis = load(folder / "review.json")
    original = load(folder / "receipt.json")
    checked(
        basis["session"] == original["day"] == day
        and basis["receipt_sha256"] == sha(folder / "receipt.json"),
        "wrong membership record date",
    )
    for record in original["attempts"].values():
        if record.get("file"):
            checked(sha(folder / record["file"]) == record["sha256"], "observation changed")
    event, _, expected = plan()
    stock_list = pd.read_parquet(folder / "membership.parquet")
    official = pd.read_excel(folder / "current.xls", dtype=str)
    checked(
        stock_list.code.is_unique
        and set(stock_list.code) == expected
        and len(expected) == 300
        and set(official.iloc[:, 4]) == {c[-6:] for c in expected}
        and len(official) == 300
        and set(official.iloc[:, 0]) == {day.replace("-", "")}
        and stock_list.updateDate.max() >= event.effective
        and stock_list.updateDate.max() <= day
        and basis["received"] == basis["requested"]
        and basis["observed"][:10] == day,
        "daily constituent sources or sample incomplete",
    )
    return basis, expected


def latest_daily(day):
    # A single all-market response can take much longer than a small per-security query.
    signal.alarm(240)
    try:
        rs = bs.query_daily_history_k_AStock(date=day)
        check_result(rs)
        rows = []
        while rs.next():
            values = rs.get_row_data()
            checked(len(values) == len(rs.fields), "malformed daily observation")
            rows.append(values)
        check_result(rs)
        checked(rows, "data not yet available")
        return pd.DataFrame(rows, columns=rs.fields)
    finally:
        signal.alarm(0)


def fetch():
    started = now()
    day = started.date().isoformat()
    checked(day in calendar() and started.hour >= 15, "outside current post-close session")
    receipt = load(ROOT / "reports/freshness.json")
    basis = ROOT / receipt["source_folder"]
    valid, expected = checked_members(basis, day)
    checked(receipt == valid, "need matching observation receipt")
    folder = STORE / day / started.strftime("%H%M%S%f")
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(
        session=day,
        start=started.isoformat(),
        constituents=str(basis.relative_to(ROOT)),
        receipt_sha=sha(basis / "receipt.json"),
        source="BaoStock query_daily_history_k_AStock",
        research_only=True,
        signal_generated=False,
    )
    try:
        connect()
        raw = latest_daily(day)
        stamp = now()
        checked(stamp.date() == started.date(), "crossed calendar day")
        data = raw.loc[raw.code.isin(expected)].copy()
        path = folder / "snapshot.parquet"
        data.to_parquet(path, index=False, compression="zstd")
        meta.update(
            received=stamp.isoformat(),
            sha256=sha(path),
            rows=len(data),
            fields=data.columns.tolist(),
            before_cutoff=before_cutoff(stamp.isoformat()),
        )
        print(folder, meta)
    except Exception as exc:
        signal.alarm(0)
        meta.update(error=type(exc).__name__, received=now().isoformat(), before_cutoff=False)
        raise
    finally:
        immutable(folder / "receipt.json", meta)
        signal.alarm(15)
        bs.logout()
        signal.alarm(0)
    return folder


def review(folder):
    meta = load(folder / "receipt.json")
    day = meta["session"]
    checked(
        meta["research_only"]
        and not meta["signal_generated"]
        and day == folder.parent.name
        and meta["received"][:10] == meta["start"][:10] == day
        and meta["start"] <= meta["received"],
        "inconsistent arrival record",
    )
    src = ROOT / meta["constituents"]
    checked(sha(src / "receipt.json") == meta["receipt_sha"], "constituent input changed")
    receipt, expected = checked_members(src, day)
    if "error" in meta:
        return dict(
            session=day,
            arrival=meta["received"],
            state="failed",
            reason=meta["error"],
            signal_generated=False,
        )
    p = folder / "snapshot.parquet"
    checked(
        sha(p) == meta["sha256"] and meta["before_cutoff"] == before_cutoff(meta["received"]),
        "edited daily tape or incorrect cutoff flag",
    )
    data = pd.read_parquet(p)
    checked(
        len(data) == meta["rows"] == 300
        and set(data.date) == {day}
        and set(data.code) == expected
        and data.code.is_unique
        and data.columns.tolist() == meta["fields"],
        "missing securities",
    )
    cleaned = checked_bars(data[STOCK_FIELDS.split(",")])
    active = data.loc[data.tradestatus.eq("1"), COLS].replace("", np.nan).astype(float)
    checked(np.isfinite(active.to_numpy()).all() and active.turn.ge(0).all(), "invalid snapshot fields")
    pairs = []
    for row in receipt["quote_checks"]:
        code = row["code"]
        if code not in expected:
            continue
        sample = pd.read_parquet(src / f"{code}.parquet")
        pd.testing.assert_frame_equal(
            sample, data.loc[data.code == code, sample.columns].reset_index(drop=True), check_exact=True
        )
        pairs.append(code)
    checked(len(pairs) >= 4, "insufficient daily cross checks")
    out = dict(
        session=day,
        arrival=meta["received"],
        state="observed" if meta["before_cutoff"] else "late",
        before_cutoff=meta["before_cutoff"],
        signals_allowed=False,
        signal_generated=False,
        rows=len(data),
        active=int(cleaned.tradestatus.sum()),
        samples=sorted(pairs),
        sha256=sha(p),
        path=str(p.relative_to(ROOT)),
        source_session=meta["constituents"],
        missing=active.isna().sum().to_dict(),
        zeros=active.eq(0).sum().to_dict(),
    )
    immutable(folder / "review.json", out)
    return out


def audit():
    receipts = sorted(STORE.glob("*/*/receipt.json"))
    checked(receipts, "no daily snapshot stored")
    items = [review(p.parent) for p in receipts]
    write_json(ROOT / "reports/growth_observations.json", dict(research_input=False, records=items))
    for r in items:
        print(
            r["session"],
            r["arrival"],
            r["state"],
            "rows",
            r.get("rows", 0),
            "matched",
            len(r.get("samples", [])),
            "· 未生成交易信号",
        )
    return items


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    if p.parse_args().fetch:
        fetch()
    audit()
