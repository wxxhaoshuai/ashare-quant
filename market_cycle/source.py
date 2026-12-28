"""Validate aligned CSI closes. No brokerage, security list or positions in any request."""

import json
import subprocess
import time
from datetime import date, timedelta
from decimal import Decimal

from alpha.common import guard, read, sha, write
from forward.clock_cn import FIRST as START
from forward.clock_cn import LAST, iso, local, now, parse, trading
from market_cycle import CODES, DATA, FIRST

URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"


def latest(clock):
    t = local(clock)
    day = t.date()
    guard(START <= day <= LAST, "当前日期超过已核准的交易日历")
    if t.hour < 15:
        day -= timedelta(days=1)
    while day >= START and not trading(str(day)):
        day -= timedelta(days=1)
    guard(day >= START, "缺少可用的完整交易日")
    return str(day)


def sessions(day):
    from universe import calendar

    end = date.fromisoformat(day)
    guard(str(end) == day and START <= end <= LAST and trading(day), "收盘日期不合规")
    historical = [d for d in calendar() if FIRST <= d <= day]
    official = [
        str(START + timedelta(days=n))
        for n in range((end - START).days + 1)
        if trading(str(START + timedelta(days=n)))
    ]
    guard(
        historical
        and historical[0] == FIRST
        and historical == sorted(set(historical))
        and [d for d in historical if d >= str(START)]
        == [d for d in official if d <= "2026-12-31"],
        "两份交易日历不一致",
    )
    return [d for d in historical if d < str(START)] + official


def url(code, day, *, names=CODES, first=FIRST):
    guard(
        code in names
        and trading(day)
        and FIRST <= first <= day
        and str(date.fromisoformat(first)) == first,
        "未知指数或非交易日",
    )
    return f"{URL}?indexCode={code}&startDate={first.replace('-', '')}&endDate={day.replace('-', '')}"


def value(x):
    guard(type(x) in (int, Decimal) and abs(x) < 10**7, "点位类型或范围错误")
    cents = x * 100
    guard(int(cents) == cents, "指数点位超过两位小数")
    return int(cents)


def decode(
    raw,
    code,
    days,
    *,
    names=CODES,
    allow_close_only=False,
    full_names=None,
    retrospective_before=None,
):
    r = json.loads(raw, parse_float=Decimal)
    guard(
        isinstance(r, dict)
        and isinstance(r.get("data"), list)
        and str(r.get("code")) == "200"
        and r.get("success") is True
        and code in names,
        "中证指数未返回有效数据",
    )
    ticks = r["data"]
    guard(
        len(ticks) == len(days) and days and days == sorted(set(days)),
        f"{code} 缺少或重复了交易日，实际 {len(ticks)}，应有 {len(days)}",
    )
    series = []
    for d, row in zip(days, ticks, strict=True):
        guard(
            isinstance(row, dict)
            and isinstance(row.get("indexNameCn"), str)
            and row.get("indexCode") == code
            and row.get("tradeDate") == d.replace("-", "")
            and row["indexNameCn"].replace(" ", "") == names[code],
            f"{d} 指数身份、时间或顺序不符",
        )
        if full_names is not None:
            guard(
                row.get("indexNameCnAll") == full_names[code], f"{code} 指数全称不匹配"
            )
        c = value(row["close"])
        guard(c > 0, f"{d} 收盘必须为正数")
        missing_ohl = all(row[k] is None for k in ("open", "high", "low"))
        # Some CSI end-of-day industry series publish no intraday range at all.
        # Never invent an open or extremes, or exempt a partly filled range.
        if not (allow_close_only and missing_ohl):
            o, h, low = (value(row[k]) for k in ("open", "high", "low"))
            guard(0 < low <= min(c, o) <= max(c, o) <= h, f"{d} 指数价格异常")
        if retrospective_before and d < retrospective_before and row["change"] is None:
            # The published back-history of 932588 contains a percentage and
            # two closes, but no absolute change. Verify that the rounded
            # percentage and both rounded closes can describe the same move.
            bps = value(row["changePct"])
            guard(
                row.get("consNumber") is None and missing_ohl and bps > -10000,
                "回溯行情类型有误",
            )
            if series:
                prev = series[-1]
                guard(
                    (2 * c - 1) * 20000 <= (20000 + 2 * bps + 1) * (2 * prev + 1)
                    and (2 * c + 1) * 20000 >= (20000 + 2 * bps - 1) * (2 * prev - 1),
                    f"{code} {d} 回算涨跌幅与前收不符",
                )
        elif series:
            guard(
                abs(c - series[-1] - value(row["change"])) <= 1,
                f"{code} {d} 昨收不连续",
            )
        series.append(c)
    return series


def fetch(code, day, *, names=CODES, first=FIRST):
    return subprocess.check_output(
        [
            "curl",
            "-q",
            "--fail",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--connect-timeout",
            "12",
            "--max-time",
            "45",
            "--max-filesize",
            "3500000",
            url(code, day, names=names, first=first),
        ],
        timeout=48,
    )


def collect(day, *, clock=now, getter=fetch, root=DATA):
    guard(latest(clock()) == day, "只允许获取最近已结束的交易日")
    folder = root / day
    success = folder / "complete.json"
    if success.exists():
        return load(day, clock=clock, root=root)
    days = sessions(day)
    for i, code in enumerate(CODES):
        f = folder / f"{code}.json"
        receipt = f.with_suffix(".info.json")
        if f.exists() and receipt.exists():
            _read(folder, code, days, clock())
            continue
        if i:
            time.sleep(1)
        start = clock()
        guard(latest(start) == day, "收盘日期变化，暂停更新")
        raw = getter(code, day)
        t = clock()
        guard(t >= start and latest(t) == day, "时钟回拨或收盘日期变化，放弃报价")
        decode(raw, code, days)
        write(f, raw, sealed=True)
        write(
            receipt,
            {"source": url(code, day), "received": iso(t), "sha256": sha(f)},
            sealed=True,
        )
    files = {
        f.name: sha(f)
        for c in CODES
        for f in (folder / f"{c}.json", folder / f"{c}.info.json")
    }
    guard(latest(clock()) == day, "收盘日期变化，放弃本次更新")
    data = {c: _read(folder, c, days, clock()) for c in CODES}
    check_previous(root, days, data, clock=clock)
    write(
        success,
        {"first": FIRST, "last": day, "count": len(days), "files": files},
        sealed=True,
    )
    return load(day, clock=clock, root=root)


def _read(folder, code, days, at):
    f = folder / f"{code}.json"
    info = read(f.with_suffix(".info.json"))
    guard(
        isinstance(info, dict) and isinstance(info.get("received"), str),
        "来源凭据不完整",
    )
    stamp = parse(info["received"])
    guard(
        stamp <= local(at)
        and latest(stamp) == days[-1]
        and info["source"] == url(code, days[-1])
        and sha(f) == info["sha256"],
        "指数来源、时间或指纹不符",
    )
    return decode(f.read_bytes(), code, days)


def load(day, *, clock=now, root=DATA):
    at = clock()
    days = sessions(day)
    guard(day <= latest(at), "不能提前读取收盘价")
    folder = root / day
    manifest = read(folder / "complete.json")
    files = {
        f.name: sha(f)
        for c in CODES
        for f in (folder / f"{c}.json", folder / f"{c}.info.json")
    }
    guard(
        manifest == {"first": FIRST, "last": day, "count": len(days), "files": files},
        "四组指数的归档不一致",
    )
    return days, {c: _read(folder, c, days, at) for c in CODES}


def check_previous(root, days, series, *, clock=now):
    earlier = sorted(
        p.parent.name
        for p in root.glob("????-??-??/complete.json")
        if p.parent.name < days[-1]
    )
    if earlier:
        ds, prior = load(earlier[-1], root=root, clock=clock)
        guard(
            days[: len(ds)] == ds
            and all(series[c][: len(ds)] == prior[c] for c in CODES),
            "已发布的指数序列发生修订，需要核对",
        )


def archive_day(clock=now, root=DATA):
    end = latest(clock())
    ready = sorted(
        f.parent.name
        for f in root.glob("????-??-??/complete.json")
        if f.parent.name <= end
    )
    guard(bool(ready), "尚无可用的牛熊观察档案")
    return ready[-1]
