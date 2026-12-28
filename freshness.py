"""Manual point-in-time data checks. Never substitute yesterday's list for a missing one."""

import argparse
import json
import signal
from datetime import date, datetime

import pandas as pd

from fetch_notices import ARCHIVE, LATEST, fetch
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
from membership import MembershipReplay
from paper import immutable
from probe import members
from reconcile import checked
from universe import anchor, calendar, fingerprint, identifier, read_change

CACHE = DATA / "observations"
NOTICE = 3006324
BASE = "2026-12-11"


def plan():
    days = calendar()
    event = read_change(NOTICE, days)
    checked(days[days.index(BASE) + 1] == event.effective, "not an adjacent session")
    rule = MembershipReplay.from_change(
        base_session=date.fromisoformat(BASE),
        effective_session=date.fromisoformat(event.effective),
        published_on=date.fromisoformat(event.known),
        base=anchor(),
        added=event.added,
        removed=event.removed,
    )
    after = rule.for_session(date.fromisoformat(event.effective), known_by=date.fromisoformat(BASE))
    return event, set(rule.before), set(after)


def now():
    return datetime.now(SHANGHAI)


def fetch_inputs():
    event, _, _ = plan()
    started = now()
    day = started.date().isoformat()
    checked(
        day in calendar() and day >= event.effective and started.hour >= 15,
        "只在本地日历覆盖的交易日收盘后采样，不能回填旧日期",
    )
    folder = CACHE / day / started.strftime("%H%M%S%f")
    folder.mkdir(parents=True, exist_ok=False)
    attempts = {}

    def record(k, fn):
        try:
            path = fn()
            attempts[k] = dict(
                file=path.name, sha256=sha(path), received=now().isoformat(timespec="seconds")
            )
        except Exception as ex:
            attempts[k] = dict(error=type(ex).__name__, received=now().isoformat(timespec="seconds"))

    def official():
        target = folder / "current.xls"
        fetch(LATEST, target)
        return target

    def vendor():
        items = request(bs.query_hs300_stocks, date=day, empty=True)
        path = folder / "membership.parquet"
        items.to_parquet(path, index=False)
        return path

    def price(code):
        field = FIELDS if code in ("sh.000300", "sh.510300") else STOCK_FIELDS
        table = request(
            bs.query_history_k_data_plus,
            code,
            field,
            day,
            day,
            frequency="d",
            adjustflag="3",
            empty=True,
        )
        path = folder / f"{code}.parquet"
        table.to_parquet(path, index=False)
        return path

    record("official", official)
    codes = ("sh.000300", "sh.510300", "sh.600000", "sz.000001", event.added[0], event.added[-1])
    try:
        connect()
    except Exception as exc:
        signal.alarm(0)
        for key in ("vendor", *codes):
            attempts[key] = dict(error=type(exc).__name__, received=now().isoformat(timespec="seconds"))
    else:
        record("vendor", vendor)
        for code in codes:
            record(code, lambda code=code: price(code))
        try:
            signal.alarm(15)
            bs.logout()
        except Exception as exc:
            print("关闭供应商连接时出现异常", type(exc).__name__)
    finally:
        signal.alarm(0)
        immutable(
            folder / "receipt.json",
            dict(
                start=started.isoformat(timespec="seconds"),
                day=day,
                finish=now().isoformat(timespec="seconds"),
                attempts=attempts,
                source="BaoStock and CSI constituent file",
            ),
        )
    return folder


def evaluate(folder):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    day = receipt["day"]
    event, prior, expected = plan()
    checked(day >= event.effective and day in calendar(), "outside observation window")
    record = receipt["attempts"]
    for item in record.values():
        if item.get("file"):
            checked(sha(folder / item["file"]) == item["sha256"], "changed observation")
    evidence = {}
    for key in ("official", "vendor"):
        item = record.get(key, {})
        if not item.get("file"):
            evidence[key] = dict(state="unavailable")
            continue
        try:
            path = folder / item["file"]
            if key == "official":
                f = pd.read_excel(path, dtype=str)
                checked(set(f.iloc[:, 1]) == {"000300"} and len(f) == 300, "wrong index")
                codes = {identifier(s) for s in f.iloc[:, 4]}
                checked(len(codes) == 300 and f.iloc[:, 0].nunique() == 1, "duplicate or mixed list")
                stamp = datetime.strptime(f.iloc[0, 0], "%Y%m%d").date().isoformat()
            else:
                codes, stamp = members(pd.read_parquet(path).to_dict("records"), day)
            evidence[key] = classify(day, event.effective, prior, expected, codes, stamp)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            evidence[key] = dict(state="invalid")
    samples = []
    for key, item in record.items():
        if key in ("official", "vendor"):
            continue
        ok = False
        if item.get("file"):
            rows = pd.read_parquet(folder / item["file"])
            if len(rows) == 1:
                row = rows.iloc[0]
                ok = bool(
                    row["date"] == day
                    and row["code"] == key
                    and 0
                    < float(row.low)
                    <= min(float(row.open), float(row.close))
                    <= max(float(row.open), float(row.close))
                    <= float(row.high)
                    and float(row.volume) > 0
                )
        samples.append(dict(code=key, current_day_bar=ok))
    result = dict(
        session=day,
        observed=receipt["finish"],
        before_cutoff=receipt["finish"] <= day + "T20:00:00+08:00",
        announcement=event.source,
        announced=event.stated,
        effective=event.effective,
        base=BASE,
        changed=len(event.added),
        previous_sha256=fingerprint(prior),
        expected_sha256=fingerprint(expected),
        sources=evidence,
        quote_checks=samples,
        received=sum(s["current_day_bar"] for s in samples),
        requested=len(samples),
        official_url=LATEST,
        notice_url="https://www.csindex.com.cn/#/about/newsDetail?id=" + event.source,
        notice_sha256=sha(ARCHIVE / f"{event.source}.pdf"),
        receipt_sha256=sha(folder / "receipt.json"),
        broker_enabled=False,
        signal_generated=False,
        source_folder=str(folder.relative_to(ROOT)),
    )
    immutable(folder / "review.json", result)
    write_json(ROOT / "reports/freshness.json", result)
    print("观测日", day, "调入调出各", len(event.added), "只")
    for k, v in evidence.items():
        print(k, v.get("stamp"), v["state"], "与调样后名单单侧差异", v.get("missing_count"))
    print("抽查当日日线", result["received"], "/", len(samples), "· 未生成交易信号")
    return result


def classify(day, effective, prior, expected, codes, stamp):
    checked(len(codes) == 300 and stamp <= day, "invalid data vintage")
    if day != effective:
        state = "not_certified_for_later_sessions"
    elif codes == expected and stamp >= effective:
        state = "current"
    elif codes == prior:
        state = "previous_basket"
    else:
        state = "review"
    return dict(
        stamp=stamp,
        count=len(codes),
        state=state,
        sha256=fingerprint(codes),
        missing_count=len(expected - codes),
        unexpected_count=len(codes - expected),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        target = fetch_inputs()
    else:
        receipts = sorted(CACHE.glob("*/*/receipt.json"))
        checked(receipts, "no receipt yet")
        target = receipts[-1].parent
    evaluate(target)
