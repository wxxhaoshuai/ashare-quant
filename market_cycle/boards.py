"""Five market indices from CSI and CNI. Never read an account or issue an order."""

import json
import subprocess
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from alpha.common import guard, read, sha, write
from forward.clock_cn import iso, local, now, parse, trading
from market_cycle import DATA, FIRST, source

ROOT = DATA / "boards"
NAMES = {
    "000001": "上证指数",
    "399001": "深证成指",
    "399006": "创业板指",
    "000688": "科创50",
    "899050": "北证50",
}
CNI = frozenset(("399001", "399006"))
CNI_URL = "https://www.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat"
CNI_FIELDS = [
    "timestamp",
    "current",
    "high",
    "open",
    "low",
    "close",
    "chg",
    "percent",
    "amount",
    "volume",
    "avg",
]


def url(code, day, *, first=FIRST):
    guard(code in NAMES and trading(day), "板块指数或日期错误")
    guard(
        first == FIRST or (code in CNI and FIRST <= first <= day and trading(first)),
        "板块增量日期或来源错误",
    )
    if code in CNI:
        return (
            f"{CNI_URL}?indexCode={code}&startDate={first}&endDate={day}&frequency=day"
        )
    return source.url(code, day, names=NAMES)


def fetch(code, day, *, first=FIRST):
    """A single request for this date range. HTTP and transport errors propagate."""
    address = url(code, day, first=first)
    if code not in CNI:
        return source.fetch(code, day, names=NAMES)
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
            address,
        ],
        timeout=48,
    )


def _number(x):
    guard(type(x) in (int, Decimal) and abs(x) < 10**7, "指标格式或量级有误")
    v = Decimal(x)
    guard(v == v.quantize(Decimal("0.0001")), "行情精度异常")
    return v


def _cni(body, code, days):
    guard(
        isinstance(body, dict)
        and body.get("code") == 200
        and body.get("total") == len(days)
        and isinstance(body.get("data"), dict),
        f"{code} 国证日线不完整",
    )
    obj = body["data"]
    guard(
        obj.get("indexName") == NAMES[code]
        and obj.get("indexCode") == code
        and obj.get("item") == CNI_FIELDS
        and isinstance(obj.get("data"), list)
        and len(obj["data"]) == len(days),
        f"{code} 国证代码、行情字段或日期数量错误",
    )
    closes = []
    prior = None
    # National index data are newest first and quoted to 0.0001 point.
    # Do continuity checks at full precision before rounding once to 0.01 point.
    for d, row in zip(days, reversed(obj["data"]), strict=True):
        guard(
            isinstance(row, list) and len(row) == len(CNI_FIELDS) and row[0] == d,
            f"{code} {d} 缺少或重复交易日",
        )
        current, high, op, low, close, chg = map(_number, row[1:7])
        guard(
            current == close and 0 < low <= min(op, close) <= max(op, close) <= high,
            f"{code} {d} 价格范围错误",
        )
        if prior is not None:
            guard(
                abs(close - chg - prior) <= Decimal("0.0001"), f"{code} {d} 前收不连续"
            )
        guard(
            type(row[7]) is str and row[7].endswith("%") and close > chg,
            f"{code} {d} 涨跌幅格式错误",
        )
        pct = Decimal(row[7][:-1])
        guard(
            pct.is_finite() and abs(pct - 100 * chg / (close - chg)) <= Decimal("0.01"),
            f"{code} {d} 涨跌幅不符",
        )
        prior = close
        closes.append(int((close * 100).to_integral_value(rounding=ROUND_HALF_UP)))
    return closes


def decode(raw, code, days):
    guard(
        code in NAMES and len(days) > 0 and days == sorted(set(days)),
        "交易所指数代码或交易日序列无效",
    )
    try:
        body = json.loads(raw, parse_float=Decimal)
        if code in CNI:
            values = _cni(body, code, days)
        else:
            values = source.decode(raw, code, days, names=NAMES)
            for i, row in enumerate(body["data"][1:], 1):
                pct = 100 * Decimal(values[i] - values[i - 1]) / values[i - 1]
                guard(
                    abs(pct - _number(row["changePct"])) <= Decimal("0.01"),
                    f"{code} {days[i]} 中证涨跌幅不符",
                )
    except (ArithmeticError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"{code} 指数原始字段无效") from exc
    guard(len(values) == len(days) and all(x > 0 for x in values), "收盘价序列不完整")
    return values


def _recent_key(code, days):
    guard(code in CNI and len(days) >= 4, "只允许国证补核最后一日")
    return url(code, days[-1], first=days[-3])


def _extend(primary, supplement, code, days):
    """The same endpoint can lag by one day on a long date range. Keep both originals."""
    _recent_key(code, days)
    initial = decode(primary, code, days[:-1])
    last = decode(supplement, code, days[-3:])
    previous = json.loads(primary, parse_float=Decimal)["data"]["data"]
    current = json.loads(supplement, parse_float=Decimal)["data"]["data"]
    # Both lists are newest first. Check date, OHLC and change before rounding.
    guard(
        len(previous) >= 2
        and len(current) == 3
        and all(a[:7] == b[:7] for a, b in zip(previous[:2], current[1:], strict=True))
        and initial[-2:] == last[:2],
        f"{code} 两日重叠区间原始点位有差异",
    )
    return initial + [last[-1]]


def _needs_latest(raw, code, days, previous):
    if code not in CNI or not previous or len(days) < 4:
        return False
    body = json.loads(raw, parse_float=Decimal)
    if not isinstance(body, dict) or body.get("total") != len(days) - 1:
        return False
    # Only a complete, unchanged prefix can justify a second query.
    values = decode(raw, code, days[:-1])
    past, old = previous
    guard(
        past == days[: len(past)] and values[: len(past)] == old[code],
        f"{code} 历史收盘发生修订，需复核",
    )
    return True


def _read(folder, days, at):
    end = days[-1]
    guard(end <= source.latest(at), "尚未收盘")
    manifest = read(folder / "complete.json")
    guard(
        isinstance(manifest, dict)
        and manifest.get("first") == FIRST
        and manifest.get("last") == end
        and manifest.get("count") == len(days)
        and isinstance(manifest.get("sources"), dict)
        and set(manifest["sources"]) == set(NAMES),
        "交易板块归档不完整",
    )
    meta = manifest["sources"]
    series = {}
    for code in NAMES:
        info = meta[code]
        f = folder / (code + ".json")
        guard(
            isinstance(info, dict)
            and type(info.get("received")) is str
            and info.get("source") == url(code, end)
            and info.get("sha256") == sha(f),
            f"{code} 指数来源或指纹不符",
        )
        stamp = parse(info["received"])
        guard(
            source.latest(stamp) == end and stamp <= local(at), f"{code} 时间记录不符"
        )
        primary = f.read_bytes()
        if "supplement" in info:
            patch = info["supplement"]
            tail = folder / (code + ".tail.json")
            guard(
                isinstance(patch, dict)
                and patch.get("source") == _recent_key(code, days)
                and patch.get("sha256") == sha(tail)
                and type(patch.get("received")) is str,
                f"{code} 补充凭证来源或指纹不符",
            )
            received = parse(patch["received"])
            guard(
                stamp <= received <= local(at) and source.latest(received) == end,
                f"{code} 补充时间记录不符",
            )
            series[code] = _extend(primary, tail.read_bytes(), code, days)
        else:
            series[code] = decode(primary, code, days)
    return series, meta


def _verified(day, clock, root):
    days = source.sessions(day)
    at = clock()
    series, meta = _read(root / day, days, at)
    return days, series, meta


def load(day, *, clock=now, root=ROOT):
    """Read only. All five official series must have exactly the same trading days."""
    days, series, _ = _verified(day, clock, root)
    return days, series


def sources(day, *, clock=now, root=ROOT):
    return _verified(day, clock, root)[2]


def collect(day, *, clock=now, getter=fetch, root=ROOT, tail_getter=None):
    """Explicit online refresh. Publish all five files and receipt together or none."""
    last = clock()
    guard(source.latest(last) == day, "只能获取最近已收盘的交易日")
    if (root / day).exists():
        return load(day, clock=clock, root=root)
    days = source.sessions(day)
    older = sorted(
        p.parent.name
        for p in root.glob("????-??-??/complete.json")
        if p.parent.name < day
    )
    previous = load(older[-1], clock=clock, root=root) if older else None
    if getter is fetch and tail_getter is None:
        tail_getter = fetch
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".working-") as tmp:
        folder = Path(tmp) / day
        meta = {}
        for i, code in enumerate(NAMES):
            if i:
                time.sleep(1)
            start = clock()
            guard(
                last <= start and source.latest(start) == day,
                "时钟或收盘日变化，暂停板块更新",
            )
            raw = getter(code, day)
            end = clock()
            guard(
                start <= end and source.latest(end) == day,
                "时钟或收盘日变化，取消板块更新",
            )
            last = end
            extra = None
            if tail_getter is not None and _needs_latest(raw, code, days, previous):
                time.sleep(2)
                start = clock()
                guard(
                    last <= start and source.latest(start) == day,
                    "时钟或收盘日变化，取消补充查询",
                )
                tail = tail_getter(code, day, first=days[-3])
                last = clock()
                guard(
                    start <= last and source.latest(last) == day,
                    "时钟或收盘日变化，取消补充归档",
                )
                values = _extend(raw, tail, code, days)
                target = folder / (code + ".tail.json")
                write(target, tail, sealed=True)
                extra = {
                    "source": _recent_key(code, days),
                    "received": iso(last),
                    "sha256": sha(target),
                }
            else:
                values = decode(raw, code, days)
            if previous:
                past, old = previous
                guard(
                    days[: len(past)] == past and values[: len(past)] == old[code],
                    f"{code} 历史收盘发生修订，需复核",
                )
            f = folder / (code + ".json")
            write(f, raw, sealed=True)
            meta[code] = {
                "source": url(code, day),
                "sha256": sha(f),
                "received": iso(end),
            }
            if extra is not None:
                meta[code]["supplement"] = extra
        write(
            folder / "complete.json",
            {"first": FIRST, "last": day, "count": len(days), "sources": meta},
            sealed=True,
        )
        at = clock()
        guard(last <= at and source.latest(at) == day, "时钟或收盘日变化，取消板块更新")
        _read(folder, days, at)
        folder.rename(root / day)
    return load(day, clock=clock, root=root)
