"""Strictly lagged exchange activity for the live research view. Never an execution condition."""

import argparse
from types import SimpleNamespace

import numpy as np

from flow import margin
from flow.funding import window
from forward import HOME
from forward.clock_cn import now, shift, trading
from growth.design import load
from ingest import sha, write_json
from reconcile import checked


def days_for(day):
    checked(trading(day) and day <= now().date().isoformat(), "信号日无效")
    return [shift(day, -n) for n in range(21, 0, -1)]


def collect(day, fetch=False):
    ds = days_for(day)
    evidence = HOME / "financing" / day
    marker = evidence / "receipt.json"
    # Reuse already checked exchange daily originals. Only new dates or new summary
    # ranges are appended to the raw cache. The earlier studies remain sealed.
    checked(fetch or marker.is_file(), "融资核验凭证缺失，离线复核不会补写")
    files = margin.resources(ds, fetch=fetch and not marker.exists())
    values, raw = margin.normalized(ds)
    note = margin.metadata(files, ds, values, raw)
    checked(
        values.date.nunique() == len(ds) and values.date.max() < day, "融资信息跨日"
    )
    if marker.exists():
        checked(load(marker) == note, "融资原件与留存记录不一致")
    else:
        write_json(marker, note)
    return values, note, sha(marker)


def snapshot(day, bars, codes, fetch=False):
    values, note, fingerprint = collect(day, fetch)
    days = days_for(day) + [day]
    amt = bars.loc[bars.date.isin(days) & bars.code.isin(codes)]
    book = amt.pivot(index="date", columns="code", values="amount").reindex(
        index=days, columns=codes
    )
    panel = SimpleNamespace(
        days=days,
        t={d: i for i, d in enumerate(days)},
        j={c: i for i, c in enumerate(codes)},
        amount=book.to_numpy(dtype=float, na_value=np.nan),
    )
    df = window(panel, day, list(codes), values, note)
    return df.set_index("code"), {
        "first": days[1],
        "last": days[-2],
        "sha256": fingerprint,
        "rows": len(values),
        "covered": int(df.buy_share.notna().sum()),
        "median": float(df.credit_median.iloc[0]),
        "alerts": note["summary"]["balance_alert_days"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("day")
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    _, meta, receipt = collect(args.day, args.fetch)
    print(meta["as_of"], meta["summary"], receipt)
