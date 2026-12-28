"""One immutable daily market snapshot per signal day, isolated from backtests.

Usage: python -s -m forward.daily 2026-12-25 --fetch
Without --fetch the command verifies the normalized tables against their raw inputs.
Increments include the preceding close as a consistency check. All prices are integer
fen, volumes are shares and turnover amounts are yuan. Index points use 1/100 units.
"""

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from assemble import checked_bars
from fetch_notices import LATEST, fetch
from forward import BENCH, HOME
from forward.clock_cn import CN, iso, now, trading
from freshness import plan
from ingest import (
    FIELDS,
    RAW,
    STOCK_FIELDS,
    bs,
    checkpoint,
    connect,
    request,
    sha,
    write_json,
)
from probe import members
from reconcile import checked
from universe import fingerprint, identifier

BASE = HOME / "daily"
VERSION = "forward.daily.1"
SESSIONS = 298
VALUE = ["turn", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]
PRICE = ["open", "high", "low", "close", "preclose"]
STOCK = STOCK_FIELDS + "," + ",".join(VALUE)
COLUMNS = FIELDS.split(",") + ["tradestatus", "isST", "open_active", *VALUE]
COMPARE = [k for k in COLUMNS if k not in VALUE]


def _json(path):
    return json.loads(path.read_bytes())


def _isoday(day):
    return isinstance(day, str) and day == date.fromisoformat(day).isoformat()


def _closed(day):
    checked(
        isinstance(day, str) and "2026-12-14" <= day and trading(day),
        "请指定调样后已收盘的交易日",
    )
    cutoff = datetime.combine(date.fromisoformat(day), datetime.min.time(), CN).replace(
        hour=15
    )
    checked(now() >= cutoff, "不能使用未收盘或未来日期")


def _source(path, origin="BaoStock"):
    receipt = _json(path.with_suffix(".json"))
    checked(
        receipt["source"] == origin and receipt["sha256"] == sha(path),
        "原始记录或凭据变更 " + path.name,
    )
    return receipt


def _parquet(path):
    receipt = _source(path)
    frame = pd.read_parquet(path)
    checked(
        len(frame) == receipt["rows"] and frame.columns.tolist() == receipt["fields"],
        "原件行列与凭据不符",
    )
    return frame


def _days(day):
    """Use the locally archived trade calendar and the exchange year schedule together."""
    _closed(day)
    cal = _parquet(RAW / "calendar.parquet")
    history = cal.loc[
        cal.is_trading_day.eq("1") & cal.calendar_date.le(day), "calendar_date"
    ].tolist()
    start, stop = date(2026, 1, 1), date.fromisoformat(day)
    full = [
        (start + timedelta(days=i)).isoformat() for i in range(1 + (stop - start).days)
    ]
    sessions = [d for d in full if trading(d)]
    checked(
        [d for d in history if d >= "2026-01-01"]
        == [d for d in sessions if d <= "2026-12-31"],
        "交易所与归档交易日历不一致",
    )
    timeline = ([d for d in history if d < "2026-01-01"] + sessions)[-SESSIONS:]
    checked(
        len(timeline) == SESSIONS
        and timeline == sorted(set(timeline))
        and timeline[-1] == day,
        "交易日历不完整",
    )
    return timeline


def _official(path):
    frame = pd.read_excel(path, dtype=str)
    checked(
        len(frame) == 300
        and frame.shape[1] >= 8
        and frame.iloc[:, 0].nunique(dropna=False) == 1
        and frame.iloc[:, 1].eq("000300").all(),
        "中证成分原件日期、数量或指数不符",
    )
    stamp = datetime.strptime(frame.iloc[0, 0], "%Y%m%d").date().isoformat()
    codes = [identifier(c) for c in frame.iloc[:, 4]]
    checked(
        len(set(codes)) == 300
        and all(
            ex == ("上海证券交易所" if c.startswith("sh.") else "深圳证券交易所")
            for c, ex in zip(codes, frame.iloc[:, 7], strict=True)
        ),
        "中证成分有重复或市场错误",
    )
    return set(codes), stamp


def _fetch_official(raw, day):
    target = raw / "official.xls"
    if target.exists() and target.with_suffix(".json").exists():
        return
    with TemporaryDirectory(dir=raw) as folder:
        temp = Path(folder) / "current.xls"
        try:
            fetch(LATEST, temp)
        except (OSError, subprocess.SubprocessError):
            if day <= "2026-12-31":
                print("中证官网暂不可用，核对当月调样公告和供应商名单")
                return
            raise
        _, stamp = _official(temp)
        if stamp != day and day <= "2026-12-31":
            print("中证最新清单日期不对应，核对当月调样公告和供应商名单")
            return
        checked(stamp == day, "中证官网尚无对应收盘日的成分清单")
        temp.replace(target)
        write_json(
            target.with_suffix(".json"),
            {
                "source": LATEST,
                "sha256": sha(target),
                "rows": 300,
                "retrieved": iso(now()),
            },
        )


def _roster(raw, day, vendor=None):
    if vendor is None:
        vendor = _parquet(raw / "membership.parquet")
    codes, stamp = members(vendor.to_dict("records"), day)
    checked(
        _isoday(stamp)
        and stamp >= "2026-12-14"
        and vendor.code_name.str.strip().ne("").all()
        and vendor.code_name.notna().all(),
        "成分版本过早或名称有缺失",
    )
    official = raw / "official.xls"
    official_day = None
    if official.exists():
        _source(official, LATEST)
        current, official_day = _official(official)
        checked(
            official_day == day and current == codes, "中证与供应商的收盘成分不一致"
        )
    if day <= "2026-12-31":
        event, _, expected = plan()
        checked(
            event.known <= event.effective <= day and codes == expected,
            "股票池与当月中证调样公告不一致",
        )
    else:
        checked(official_day == day, "后续调样需本日中证正式名单")
    return vendor, {
        "membership_day": stamp,
        "official_day": official_day,
        "roster_sha256": fingerprint(codes),
    }


def _members(raw, day, industry=None):
    vendor, info = _roster(raw, day)
    if industry is None:
        industry = _parquet(raw / "industry.parquet")
    checked(
        not industry.empty
        and industry.code.is_unique
        and industry.updateDate.nunique(dropna=False) == 1
        and _isoday(industry.updateDate.iloc[0])
        and industry.updateDate.iloc[0] < day,
        "行业快照时间或代码不符",
    )
    joined = (
        vendor[["code", "code_name"]]
        .rename(columns={"code_name": "name"})
        .merge(
            industry[["code", "industry", "industryClassification"]],
            on="code",
            how="left",
            validate="1:1",
        )
    )
    checked(
        joined.industryClassification.eq("证监会行业分类").all()
        and joined.industry.notna().all()
        and joined.industry.str.fullmatch(r"[A-Z]\d{2}.+").all(),
        "成分行业分类缺失",
    )
    info["industry_day"] = industry.updateDate.iloc[0]
    return joined[["code", "name", "industry"]].sort_values(
        "code", ignore_index=True
    ), info


def _history(raw, roster):
    basics = _parquet(RAW / "basic.parquet")
    unknown = set(roster.code) - set(basics.code)
    if unknown:
        basics = _parquet(raw / "basic.parquet")
    checked(
        basics.code.is_unique and set(roster.code) <= set(basics.code), "缺少上市日期"
    )
    ipo = basics.set_index("code").loc[roster.code, "ipoDate"]
    checked(
        ipo.notna().all() and ipo.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all(),
        "上市日期异常",
    )
    return ipo.to_dict()


def _expected(code, days, ipo, prior=None):
    start = ipo.get(code, days[0])
    if prior and code in prior["codes"]:
        start = max(start, prior["day"])
    return [d for d in days if d >= start]


def _keys(frame, code, days):
    fields = FIELDS if code == BENCH else STOCK
    checked(
        len(days) > 0
        and frame.columns.tolist() == fields.split(",")
        and frame.code.eq(code).all()
        and frame.date.tolist() == days,
        "日期、代码或字段有误，不能补零或跳日 " + code,
    )
    if code != BENCH:
        checked(frame.adjustflag.eq("3").all(), "日线必须为未复权 " + code)


def _normalize(stocks, index):
    """Stock decimals must be exact cents. Only the index may need rounding."""
    daily = checked_bars(stocks.copy())
    for k in VALUE:
        v = pd.to_numeric(daily[k].mask(daily[k].eq("")), errors="raise").astype(float)
        checked(
            not np.isinf(v).any() and (k != "turn" or (v.dropna() >= 0).all()),
            "换手或估值异常 " + k,
        )
        daily[k] = v.where(daily.tradestatus)
    q = index.copy()
    for k in PRICE:
        q[k] = [
            str(Decimal(x).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
            for x in q[k]
        ]
    ix = checked_bars(q.assign(adjustflag="3", tradestatus="1", isST="0"))
    for k in VALUE:
        ix[k] = np.nan
    bars = pd.concat([ix[COLUMNS], daily[COLUMNS]], ignore_index=True)
    checked(
        bars.volume.mod(1).eq(0).all() and bars.volume.lt(2**63).all(),
        "成交量不是合法整股",
    )
    bars["volume"] = bars.volume.astype("int64")
    return bars


def _combine(first, tail, prior, day, codes):
    """Keep prior valuations as observed even if the data vendor later revised them."""
    if prior is None:
        return tail
    old = prior["bars"]
    old = old.loc[old.date.ge(first) & old.code.isin(codes)]
    for_check = old[old.date == prior["day"]][COMPARE]
    common = tail[tail.date == prior["day"]][COMPARE]
    checked(
        first <= prior["day"] < day
        and for_check.reset_index(drop=True).equals(
            common[common.code.isin(prior["codes"])].reset_index(drop=True)
        ),
        "增量衔接日行情被修订或存在缺口",
    )
    add = tail.loc[~tail.code.isin(prior["codes"]) | tail.date.gt(prior["day"])]
    return pd.concat([old, add], ignore_index=True).sort_values(
        ["code", "date"], ignore_index=True
    )


def _verify_grid(frame, roster, days, ipo):
    counts = {BENCH: len(days)}
    for code in roster.code:
        checked(
            ipo[code] <= days[0] or ipo[code] in days, "上市日期不在交易日历 " + code
        )
        counts[code] = sum(d >= ipo[code] for d in days)
    checked(
        len(roster) == 300
        and len(counts) == 301
        and min(counts.values()) > 0
        and frame.columns.tolist() == COLUMNS
        and frame.groupby("code").size().to_dict() == counts
        and frame.code.is_monotonic_increasing
        and not frame.duplicated(["date", "code"]).any()
        and frame.date.isin(days).all()
        and frame.groupby("code").date.last().eq(days[-1]).all()
        and frame.date.ge(frame.code.map(ipo).fillna(days[0])).all()
        and (
            frame.code.ne(frame.code.shift())
            | frame.date.gt(frame.date.shift(fill_value=""))
        ).all(),
        "行业、交易日或证券行数不全",
    )
    return {c: n for c, n in counts.items() if n < len(days)}


def _assemble(day, prior):
    raw = BASE / day / "raw"
    days = _days(day)
    roster, meta = _members(raw, day)
    ipo = _history(raw, roster)
    names = [BENCH, *roster.code]
    batch = {}
    observed = []
    cutoff = datetime.fromisoformat(day + "T15:00:00+08:00")
    for code in names:
        path = raw / f"{code}.parquet"
        f = _parquet(path)
        received = datetime.fromisoformat(_json(path.with_suffix(".json"))["retrieved"])
        checked(
            received.utcoffset() is not None and cutoff <= received <= now(),
            "采集时间与行情日期不符 " + code,
        )
        observed.append(received)
        _keys(f, code, _expected(code, days, ipo, prior))
        batch[code] = f
    index = batch.pop(BENCH)
    tail = _normalize(pd.concat(batch.values(), ignore_index=True), index)
    bars = _combine(days[0], tail, prior, day, names)
    short = _verify_grid(bars, roster, days, ipo)
    fresh = bars.loc[bars.date.eq(day) & bars.code.ne(BENCH)]
    active = bars.loc[bars.tradestatus & bars.code.ne(BENCH)]
    meta.update(
        version=VERSION,
        day=day,
        first=days[0],
        last=days[-1],
        days=days,
        sessions=len(days),
        rows=len(bars),
        stocks=len(roster),
        index=BENCH,
        short_history=short,
        active=int(fresh.tradestatus.sum()),
        st=int(fresh.isST.sum()),
        active_missing=active[VALUE].isna().sum().to_dict(),
        units={
            "stock": "fen",
            "index": "0.01 points",
            "volume": "shares",
            "amount": "yuan",
            "turn": "percent",
        },
        adjustment="3",
        provider="BaoStock",
        official_url=LATEST if meta["official_day"] else None,
        parent_day=prior["day"] if prior else None,
        parent_sha256=prior["sha256"] if prior else None,
        raw_rows=len(tail),
        retrieved_from=iso(min(observed)),
        retrieved_to=iso(max(observed)),
    )
    return bars, roster, meta


def _inputs(root):
    raw = root / "raw"
    checked(raw.is_dir(), "尚未取得原始行情")
    return {
        p.name: sha(p)
        for p in sorted(raw.iterdir())
        if p.is_file() and p.suffix in {".json", ".parquet", ".xls"}
    }


def read(day: str):
    """Read a committed date only. This path never calls the network or changes files."""
    _closed(day)
    root = BASE / day
    marker = root / "manifest.json"
    m = _json(marker)
    meta = m["meta"]
    checked(
        meta["version"] == VERSION
        and meta["day"] == day
        and meta["days"] == _days(day),
        "行情版本、交易日历或研究日期变化",
    )
    checked(
        m["raw"] == _inputs(root)
        and m["lineage"] == sha(root / "lineage.json")
        and all(
            sha(root / p) == m["tables"][p] for p in ("bars.parquet", "members.parquet")
        ),
        "原始或标准化行情文件变更",
    )
    frame = pd.read_parquet(root / "bars.parquet")
    roster = pd.read_parquet(root / "members.parquet")
    checked(
        meta["rows"] == len(frame)
        and meta["roster_sha256"] == fingerprint(roster.code)
        and meta["short_history"]
        == _verify_grid(frame, roster, meta["days"], _history(root / "raw", roster)),
        "日线或成分信息与清单不符",
    )
    return frame, roster, {**meta, "sha256": sha(marker)}


def _prior(pday, checksum):
    if not pday:
        checked(checksum is None, "增量记录缺少日期")
        return None
    table, _, meta = read(pday)
    checked(meta["sha256"] == checksum, "增量来源版本变化")
    return {"day": pday, "bars": table, "codes": set(table.code), "sha256": checksum}


def verify(day):
    """Reparse every raw file, including overlap, then compare exact normalized values."""
    bars, stock, info = read(day)
    prior = _prior(info["parent_day"], info["parent_sha256"])
    fresh, roster, meta = _assemble(day, prior)
    pd.testing.assert_frame_equal(fresh, bars, check_exact=True)
    pd.testing.assert_frame_equal(roster, stock, check_exact=True)
    checked(
        info == {**meta, "created": info["created"], "sha256": info["sha256"]},
        "日线复核数据不一致",
    )
    return info


@contextmanager
def _public_session():
    """Bound calls with the project's existing read-only client. CLI use only."""
    original_timeout = socket.getdefaulttimeout()
    alarm = signal.getsignal(signal.SIGALRM)
    try:
        connect()
        try:
            yield
        finally:
            signal.alarm(15)
            bs.logout()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, alarm)
        socket.setdefaulttimeout(original_timeout)


def _download(day, prior):
    raw = BASE / day / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    days = _days(day)
    _fetch_official(raw, day)
    with _public_session():
        checkpoint(
            raw / "membership.parquet",
            lambda: request(bs.query_hs300_stocks, date=day),
            lambda f: _roster(raw, day, f),
        )
        _roster(raw, day)
        checkpoint(
            raw / "industry.parquet",
            lambda: request(bs.query_stock_industry, date=days[-2]),
            lambda f: _members(raw, day, f),
        )
        roster, _ = _members(raw, day)
        if not set(roster.code) <= set(_parquet(RAW / "basic.parquet").code):
            checkpoint(raw / "basic.parquet", lambda: request(bs.query_stock_basic))
        ipo = _history(raw, roster)
        codes = [BENCH, *roster.code]
        for i, code in enumerate(codes, 1):
            dates = _expected(code, days, ipo, prior)
            checked(dates, "缺少交易日期 " + code)
            fields = FIELDS if code == BENCH else STOCK
            checkpoint(
                raw / f"{code}.parquet",
                lambda c=code, sel=dates, cols=fields: request(
                    bs.query_history_k_data_plus,
                    c,
                    cols,
                    sel[0],
                    day,
                    frequency="d",
                    adjustflag="3",
                ),
                lambda z, c=code, sel=dates: _keys(z, c, sel),
            )
            if i % 20 == 0 or i in {1, len(codes)}:
                print("交易日线", day, i, "/", len(codes), flush=True)


def _baseline(root, days):
    """Persist the same incremental baseline across interrupted retries."""
    path = root / "lineage.json"
    if not path.exists():
        options = [d for d in days[:-1] if (BASE / d / "manifest.json").exists()]
        pday = options[-1] if options else None
        write_json(
            path,
            {
                "day": pday,
                "sha256": sha(BASE / pday / "manifest.json") if pday else None,
            },
        )
    state = _json(path)
    checked(
        state["day"] is None or state["day"] in days[:-1], "增量基期不在可用日期范围"
    )
    return _prior(state["day"], state["sha256"])


def build(day, *, download=False):
    """Publish only after all 301 time series and both universes passed validation."""
    days = _days(day)
    root = BASE / day
    root.mkdir(parents=True, exist_ok=True)
    with (root / "writer.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "manifest.json").exists():
            return verify(day)
        prior = _baseline(root, days)
        if download:
            _download(day, prior)
        inputs = _inputs(root)
        bars, roster, meta = _assemble(day, prior)
        checked(inputs == _inputs(root), "合并时发生行情变动")
        tables = {}
        for name, df in (("bars.parquet", bars), ("members.parquet", roster)):
            target = root / name
            tmp = target.with_suffix(f".{os.getpid()}.part")
            df.to_parquet(tmp, compression="zstd", index=False)
            pd.testing.assert_frame_equal(pd.read_parquet(tmp), df, check_exact=True)
            tmp.replace(target)
            tables[name] = sha(target)
        receipt = {
            "meta": {**meta, "created": iso(now())},
            "raw": inputs,
            "lineage": sha(root / "lineage.json"),
            "tables": tables,
        }
        write_json(root / "manifest.json", receipt)
        return verify(day)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("day", help="上海时区已收盘交易日，YYYY-MM-DD")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--fetch", action="store_true", help="补齐公开日线原件并复核")
    action.add_argument(
        "--seal", action="store_true", help="仅用已有本地原件发布并复核"
    )
    args = cli.parse_args()
    info = (
        build(args.day, download=args.fetch)
        if args.fetch or args.seal
        else verify(args.day)
    )
    print(
        json.dumps(
            {k: v for k, v in info.items() if k != "days"},
            sort_keys=True,
            ensure_ascii=False,
        )
    )
