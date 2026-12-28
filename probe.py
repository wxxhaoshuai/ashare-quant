"""Week-one read-only BaoStock audit. Persist diagnostics, never raw quotes."""
import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import signal
import socket
import sys
from zoneinfo import ZoneInfo

SHANGHAI = ZoneInfo("Asia/Shanghai")
NOTICE = "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20210528_5476672.shtml"
SAMPLES = ("sh.600000", "sz.000001")
FIELDS = "date,code,open,high,low,close,volume,amount,adjustflag,tradestatus,isST"


def check_result(result):
    if result.error_code == "10002007":
        raise ConnectionError(f"BaoStock {result.error_code}: {result.error_msg}")
    if result.error_code != "0":
        raise ValueError(f"BaoStock {result.error_code}: {result.error_msg}")


def read(result):
    check_result(result)
    rows = []
    while result.next():
        values = result.get_row_data()
        if len(values) != len(result.fields):
            raise ValueError("unexpected field count")
        rows.append(dict(zip(result.fields, values)))
    check_result(result)
    if not rows:
        raise ValueError("empty response")
    return rows


def sessions(rows, start, end):
    count = (end - start).days + 1
    expected = {(start + timedelta(days=i)).isoformat() for i in range(count)}
    if len(rows) != count or {r["calendar_date"] for r in rows} != expected:
        raise ValueError("incomplete calendar")
    if any(r["is_trading_day"] not in ("0", "1") for r in rows):
        raise ValueError("unknown calendar status")
    return sorted(r["calendar_date"] for r in rows if r["is_trading_day"] == "1")


def members(rows, as_of):
    codes = {r["code"] for r in rows}
    stamps = {r["updateDate"] for r in rows}
    if len(codes) != 300 or len(rows) != 300 or len(stamps) != 1:
        raise ValueError("unexpected CSI300 count, duplicates or mixed vintages")
    if any(not re.fullmatch(r"(sh|sz)\.\d{6}", code) for code in codes):
        raise ValueError("invalid security identifier")
    stamp = stamps.pop()
    if date.fromisoformat(stamp) > date.fromisoformat(as_of):
        raise ValueError("future membership snapshot")
    return codes, stamp


def adjustment(bs):
    checks = []
    sets = []
    for day in ("2021-06-11", "2021-06-15"):
        codes, stamp = members(read(bs.query_hs300_stocks(date=day)), day)
        sets.append(codes)
        checks.append({"requested": day, "source_updated": stamp, "count": len(codes),
                       "sha256": hashlib.sha256("\n".join(sorted(codes)).encode()).hexdigest()})
    added, removed = sets[1] - sets[0], sets[0] - sets[1]
    matches = (len(added) == len(removed) == 25
               and {"sh.688111", "sh.688363"} <= added
               and {"sh.603156", "sh.601577"} <= removed)
    followup = []
    if not matches:
        for day in ("2021-06-21", "2021-06-28"):
            codes, stamp = members(read(bs.query_hs300_stocks(date=day)), day)
            later_added, later_removed = codes - sets[0], sets[0] - codes
            followup.append({"requested": day, "source_updated": stamp,
                             "added_vs_june11": len(later_added), "removed_vs_june11": len(later_removed),
                             "named_additions_match": {"sh.688111", "sh.688363"} <= later_added,
                             "named_removals_match": {"sh.603156", "sh.601577"} <= later_removed})
    return {"ok": matches, "snapshots": checks, "later_diagnostics": followup, "added": len(added),
            "removed": len(removed), "official_notice": NOTICE}


def bars(rows, days, code):
    if len(rows) != len(days) or {r["date"] for r in rows} != set(days):
        raise ValueError("bars missing, duplicated or outside requested sessions")
    suspended = 0
    for r in rows:
        if r["code"] != code or r["adjustflag"] != "3":
            raise ValueError("wrong symbol or adjustment basis")
        if r["tradestatus"] not in ("0", "1") or r["isST"] not in ("0", "1"):
            raise ValueError("unknown trading/ST status")
        if r["tradestatus"] == "0":
            suspended += 1
            continue
        o, h, low, c, vol, amount = (float(r[k]) for k in ("open","high","low","close","volume","amount"))
        if not all(map(math.isfinite, (o,h,low,c,vol,amount))) or not (
                0 < low <= min(o,c) <= max(o,c) <= h and vol >= 0 and amount >= 0):
            raise ValueError("invalid OHLC or turnover")
    return {"ok": True, "rows": len(rows), "first": days[0], "last": days[-1], "suspended": suspended}


def run(report, end):
    import baostock as bs
    report["sdk_version"] = version("baostock")
    check_result(bs.login())
    checks = report["checks"]

    def attempt(name, fn):
        try:
            checks[name] = fn()
        except ConnectionError:
            raise
        except Exception as exc:
            checks[name] = {"ok": False, "reason": str(exc)}

    try:
        attempt("historical_adjustment", lambda: adjustment(bs))
        for label, start, stop in [("2019-01", date(2019,1,1), date(2019,1,31)),
                                   ("recent", end - timedelta(days=29), end)]:
            try:
                cal = read(bs.query_trade_dates(str(start), str(stop)))
                days = sessions(cal, start, stop)
                if label == "recent":
                    days = days[-5:]
                    if len(days) != 5:
                        raise ValueError("fewer than five trading days")
                if not days:
                    raise ValueError("calendar returned no sessions")
                checks[label + "_calendar"] = {"ok": True, "sessions": days}
            except ConnectionError:
                raise
            except Exception as exc:
                checks[label + "_calendar"] = {"ok": False, "reason": str(exc)}
                continue
            for code in SAMPLES:
                def audit():
                    rs = bs.query_history_k_data_plus(code, FIELDS, days[0], days[-1],
                                                      frequency="d", adjustflag="3")
                    return bars(read(rs), days, code)
                attempt(label + "_" + code, audit)

        def dividend():
            rows = read(bs.query_dividend_data("sh.600000", "2019", "operate"))
            dates = [date.fromisoformat(row["dividOperateDate"]) for row in rows]
            return {"ok": all(d.year == 2019 for d in dates), "rows": len(rows),
                    "ex_dates": [str(d) for d in dates]}
        attempt("corporate_action", dividend)
    finally:
        bs.logout()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=date.fromisoformat, help="last completed calendar date in Shanghai")
    args = parser.parse_args()
    now = datetime.now(SHANGHAI)
    latest = now.date() if now.hour >= 20 else now.date() - timedelta(days=1)
    end = args.through or latest
    if end > latest:
        parser.error("--through exceeds the last completed sampling date")
    report = {"source": "BaoStock", "started_at": now.isoformat(), "through": str(end),
              "license_review": "pending for bulk storage", "checks": {},
              "scope": "read-only bounded sample; no portfolio or performance inference"}
    class Deadline(BaseException):
        pass

    def timeout(*_):
        raise Deadline("SDK exceeded 180-second audit deadline")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(180)
    socket.setdefaulttimeout(30)
    try:
        run(report, end)
    except (Exception, Deadline) as exc:
        report["error"] = str(exc)
    finally:
        signal.alarm(0)
    passed = bool(report["checks"]) and all(c["ok"] for c in report["checks"].values())
    report["sample_status"] = "passed" if passed and "error" not in report else "blocked"
    folder = Path(__file__).resolve().parent / "reports"
    folder.mkdir(exist_ok=True)
    path = folder / ("run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with path.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(report["sample_status"], path)
    return 0 if report["sample_status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
