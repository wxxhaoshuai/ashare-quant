"""Read dated, unadjusted closing evidence without constructing live quotes.

Use verified_close(day, symbols) offline. A manual fetch=True may query BaoStock
in the main thread. To replay a receipt, pin its source and leave fetch off. Store only
public instrument rows, never the account, positions, orders or a simulated tick.
"""

from datetime import datetime
from decimal import Decimal
from numbers import Integral

from forward import BENCH, HOME, daily
from forward import clock_cn as clock
from forward.quotes import _CODE, _price
from forward.util import check, digest, read, sealed
from ingest import FIELDS, STOCK_FIELDS, bs, request

BASE = HOME / "close_data"
SOURCE = "BaoStock/close_data"
SNAPSHOT = "BaoStock/daily"


def _snapshot(day, codes):
    frame, _, meta = daily.read(day)
    rows = frame.loc[frame.date.eq(day) & frame.code.isin(codes)].set_index("code")
    check(
        rows.index.is_unique
        and set(rows.index) == set(codes)
        and meta["day"] == day
        and meta["adjustment"] == "3",
        "周快照不包含本日全部所需未复权行情",
    )
    prices = {}
    for code in codes:
        prev, last = rows.at[code, "preclose"], rows.at[code, "close"]
        check(
            rows.at[code, "tradestatus"]
            and rows.at[code, "volume"] > 0
            and rows.at[code, "amount"] > 0
            and all(isinstance(p, Integral) and p > 0 for p in (prev, last)),
            "停牌或前收、收盘不完整 " + code,
        )
        prices[code] = {"prev": int(prev), "last": int(last)}
    return {
        "day": day,
        "source": SNAPSHOT,
        "sha256": meta["sha256"],
        "prices": prices,
    }


def _fields(code):
    return FIELDS if code == BENCH else STOCK_FIELDS


def _capture(day, code):
    fields = _fields(code)
    frame = request(
        bs.query_history_k_data_plus,
        code,
        fields,
        day,
        day,
        frequency="d",
        adjustflag="3",
    )
    check(
        len(frame) == 1 and frame.columns.tolist() == fields.split(","),
        "要求指定交易日唯一一条原始日线 " + code,
    )
    return {
        "source": SOURCE,
        "retrieved": clock.iso(clock.now()),
        "adjustment": "3",
        "row": frame.iloc[0].to_dict(),
    }


def _prices(record, day, code, cutoff):
    r = record["row"]
    check(
        record["source"] == SOURCE
        and record["adjustment"] == "3"
        and cutoff <= clock.parse(record["retrieved"]) <= clock.now()
        and set(r) == set(_fields(code).split(","))
        and all(isinstance(v, str) for v in r.values())
        and r["date"] == day
        and r["code"] == code,
        "收盘凭证日期、代码或字段异常 " + code,
    )
    if code != BENCH:
        check(
            r["adjustflag"] == "3"
            and r["tradestatus"] == "1"
            and r["isST"] in ("0", "1"),
            "停牌、复权或证券状态未知 " + code,
        )
    volume, amount = (r[k] for k in ("volume", "amount"))
    check(
        volume.isascii()
        and volume.isdigit()
        and int(volume) > 0
        and amount.isascii()
        and amount.replace(".", "", 1).isdigit()
        and Decimal(amount) > 0,
        "没有有效的当日成交量额 " + code,
    )
    prev, last, start, low, high = (
        _price(code, r[k]) for k in ("preclose", "close", "open", "low", "high")
    )
    check(
        prev > 0 and 0 < low <= min(start, last) <= max(start, last) <= high,
        "前收、收盘或高低价异常 " + code,
    )
    return {"prev": prev, "last": last}


def verified_close(day, symbols, *, fetch=False, source=None):
    """Return integer fen (index hundredths). Include the index even for cash books."""
    check(isinstance(day, str) and clock.trading(day), "须指定真实交易日")
    cutoff = datetime.fromisoformat(day + "T15:00:00+08:00")
    check(clock.now() >= cutoff, "未到上海时间当日收盘")
    check(
        isinstance(fetch, bool) and not isinstance(symbols, (str, bytes)),
        "参数格式异常",
    )
    codes = list(symbols)
    check(
        all(isinstance(c, str) and _CODE.fullmatch(c) for c in codes)
        and len(codes) == len(set(codes)),
        "证券代码非法或重复",
    )
    codes = sorted(set(codes) | {BENCH})
    check(source in (None, SNAPSHOT, SOURCE), "未知收盘凭证来源")
    published = (daily.BASE / day / "manifest.json").exists()
    if source == SNAPSHOT or (source is None and published):
        check(published, "指定日期的周快照尚未发布")
        # A damaged weekly snapshot is an audit failure. No silent provider switch.
        return _snapshot(day, codes)
    paths = {c: BASE / day / f"{c}.json" for c in codes}
    prices, hashes, missing = {}, {}, []
    for code, path in paths.items():
        if not path.exists():
            missing.append(code)
            continue
        data = read(path)
        check(data["sha256"] == digest(data["record"]), "收盘原件校验失败 " + code)
        prices[code] = _prices(data["record"], day, code, cutoff)
        hashes[code] = data["sha256"]
    if missing:
        check(fetch, "本地缺少指定日收盘原件 " + ", ".join(missing))
        with daily._public_session():
            for code in missing:
                record = _capture(day, code)
                prices[code] = _prices(record, day, code, cutoff)
                hashes[code] = digest(record)
                sealed(paths[code], {"record": record, "sha256": hashes[code]})
    return {"day": day, "source": SOURCE, "sha256": digest(hashes), "prices": prices}
