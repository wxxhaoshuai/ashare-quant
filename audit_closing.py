"""Recheck the first afternoon's raw reports offline. No trade or journal interface."""

import csv
import io
from collections import Counter
from decimal import Decimal
from hashlib import sha256

from alpha import ROOT
from alpha.common import guard, read, sha
from alpha.safeguard import SESSION, SIGNAL, verify_inputs
from forward import BENCH, quotes
from forward.clock_cn import iso, parse
from p0.preflight import SOURCES, references

HOME = ROOT / "artifacts/paper_readiness/20261228"
RAW = HOME / "close_diag150751"
SOURCE_HASH = "d62765c5d6fcb0b81e883a391a7247674ded47204413a6e030179bb060eb581f"
LATER = HOME / "close_diag154206"
LATER_HASH = "3760a97c8d8d2a3a29474f350e6bec72d52a8baf94afda3c671f40e577545ff6"
CLOSE = parse(SESSION + "T15:00:00+08:00")


def fields(code, source, text, at, prev):
    """Keep just prices and totals. This tuple has no order book or tradability."""
    if source == "tencent":
        q = quotes._tencent(code, text.split("~"))
        stamp, name = q.stamp, q.name
        prices = (q.prev, q.open, q.high, q.low, q.last)
        volume, amount = q.volume, q.amount
        if code != BENCH:
            guard((q.upper, q.lower) == quotes._band(code, prev), "价格区间变化")
    else:
        guard(source == "sina", "来源不明")
        f = text.split(",")
        guard(len(f) >= 33 and f[32] == "00", "证券状态异常或字段缺失")
        name = f[0].strip()
        stamp = quotes._stamp(f[30] + " " + f[31], "%Y-%m-%d %H:%M:%S")
        prices = tuple(quotes._price(code, f[i]) for i in (2, 1, 4, 5, 3))
        volume = quotes._number(f[8]) * (100 if code == BENCH else 1)
        amount = quotes._number(f[9], rounded=True)
    guard(CLOSE <= parse(stamp) <= at and iso(at)[:10] == SESSION, "收盘时间异常")
    prior, opening, high, low, last = prices
    guard(name and name.isprintable() and prior == prev and prev > 0, "股票或前收不符")
    guard(0 < low <= min(opening, last) <= max(opening, last) <= high, "价格关系异常")
    guard(volume > 0 and amount > 0, "成交量额缺失")
    if code != BENCH:
        upper, lower = quotes._band(code, prev)
        guard(lower <= low <= high <= upper, "超出价格区间")
        guard(
            low * (volume - 100) - 100 <= amount * 100 <= high * (volume + 100) + 100,
            "单位异常",
        )
    return prices, volume, amount


def inspect_batch(raw, codes, src, at, refs):
    codes = quotes._validated(codes, src)
    expected = {c.replace(".", ""): c for c in codes}
    guard(
        0 < len(raw) <= quotes.MAX_BYTES and not raw.split(b";")[-1].strip(),
        "报文不完整",
    )
    rows = {}
    for line in raw.split(b";"):
        if not line.strip():
            continue
        m = quotes._RECORDS[src].fullmatch(line.decode("gb18030").strip())
        guard(m and m[1] in expected, "报文含无关记录")
        c = expected[m[1]]
        guard(c not in rows, "重复代码")
        rows[c] = fields(c, src, m[2], at, refs[c])
    guard(set(rows) == set(codes), "记录不全")
    # Also run the original parser unchanged. Never substitute the daily tuple.
    strict, errors = quotes.parse(raw, codes, src)
    rejects = {}
    for err in errors:
        source, c, reason = err.split(" ", 2)
        guard(source == src and c in rows and c not in rejects, "盘口错误与代码不符")
        guard(
            reason
            == {"tencent": "买卖报价交叉或锁定", "sina": "新浪盘口价格核对异常"}[src],
            "发现其他异常",
        )
        rejects[c] = reason
    guard(set(rows) - set(strict) == set(rejects), "盘口拒绝数有误")
    return rows, rejects


def paired(a, b):
    guard(a.keys() == b.keys() and bool(a), "报价范围不符")
    for c, (prices, volume, amount) in a.items():
        other, vol, amt = b[c]
        guard(prices == other, "两处价格不一致 " + c)
        tolerance = 0 if c.startswith("sh.688") or c == BENCH else 50
        guard(
            abs(volume - vol) <= tolerance and abs(amount - amt) <= 1,
            "成交量额不一致 " + c,
        )


def capture(folder, fingerprint, plan):
    guard(sha(folder / "sources.json") == fingerprint, "原始证据目录已变")
    refs = references(plan)
    codes = [BENCH, *sorted(plan["marks"])]
    meta = read(folder / "sources.json")
    guard(len(codes) == len(refs) == 301 and meta["trade"] is False, "模拟范围异常")
    stamp = parse(meta["started"])
    guard(stamp >= CLOSE and len(meta["batches"]) == 8, "采集不完整")
    bags, rejected = {}, {}
    for src in SOURCES:
        rows, errors = {}, {}
        for i in range(0, len(codes), quotes.BATCH):
            batch = codes[i : i + quotes.BATCH]
            name = f"{src}_{i:03}.bin"
            (receipt,) = [x for x in meta["batches"] if x["file"] == name]
            raw = (folder / name).read_bytes()
            guard(sha256(raw).hexdigest() == receipt["sha256"], "行情报文已变")
            end = parse(receipt["at"])
            guard(stamp <= end and receipt["count"] == len(batch), "接收时间或条数异常")
            records, reasons = inspect_batch(raw, batch, src, end, refs)
            guard(receipt["n"] == len(records) - len(reasons), "原始解析结果不符")
            rows.update(records)
            errors.update(reasons)
            stamp = end
        bags[src], rejected[src] = rows, errors
    paired(*(bags[src] for src in SOURCES))
    return stamp, bags, rejected


def analyze(folder=RAW):
    verify_inputs()
    plan = read(ROOT / f"artifacts/forward/signals/{SIGNAL}.json")["plan"]
    stamp, bags, rejected = capture(folder, SOURCE_HASH, plan)
    end, final, errors = capture(LATER, LATER_HASH, plan)
    guard(end > stamp and not any(errors.values()), "盘后完整校验未通过")
    for src in SOURCES:
        guard(
            bags[src].keys() == final[src].keys()
            and all(row[0] == final[src][code][0] for code, row in bags[src].items()),
            "两次采集的开高低收或前收存在差异",
        )
    blocked = set.intersection(*(set(e) for e in rejected.values()))
    # Recompute first-day amounts using the already recorded midday buys.
    original = (HOME / "midday_forward_fills.csv").read_bytes()
    money, holding = Counter(), Counter()
    for r in csv.DictReader(io.StringIO(original.decode("utf-8-sig"))):
        c, acct = r["代码"], r["账户"]
        guard(r["方向"] == "买入" and r["本机记录时间"][:10] == SESSION, "首日方向不符")
        qty = int(r["数量股"])
        gross, fees, price = [
            quotes._number(r[key], 100) for key in ("成交金额元", "总成本元", "价格元")
        ]
        guard(qty > 0 and price * qty == gross, "买入量价异常")
        holding[acct, c] += qty
        money[acct] += bags[SOURCES[0]][c][0][-1] * qty - gross - fees
    codes_held = {c for _, c in holding}
    result = {
        "trade": False,
        "received": iso(stamp),
        "later_received": iso(end),
        "later_strict": {src: len(group) for src, group in final.items()},
        "paired": len(bags[SOURCES[0]]),
        "strict_rejections": {
            src: dict(Counter(e.values())) for src, e in rejected.items()
        },
        "both_rejected_held": len(codes_held & blocked),
        "holdings": len(holding),
        "stocks": len(codes_held),
        "estimated_pnl_fen": dict(money),
    }
    guard(
        len(holding) == 59 and len(codes_held) == 43 and len(money) == 3,
        "持仓范围发生变化",
    )
    if (HOME / "closing_files.json").exists():
        files = read(HOME / "closing_files.json")["files"]
        guard(
            files["close_forward_fills.csv"] == sha256(original).hexdigest(),
            "盘中与盘后分笔成交不符",
        )
        for file in ["close_forward_positions.csv", "close_forward_daily.csv"]:
            guard(files[file] == sha(HOME / file), "日结文件校验失败")
        with (HOME / "close_forward_positions.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                c = r["代码"]
                guard(holding.pop((r["账户"], c)) == int(r["数量股"]), "持仓数量不符")
                guard(
                    quotes._number(r["最近估值元"], 100) == bags[SOURCES[0]][c][0][-1],
                    "日结价格不符",
                )
        guard(not holding, "日结漏持仓")
        with (HOME / "close_forward_daily.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                guard(
                    r["收盘日"] == SESSION
                    and quotes._number(r["沪深300点"], 100)
                    == bags[SOURCES[0]][BENCH][0][-1],
                    "日结日期或指数不符",
                )
                guard(
                    Decimal(r["当日盈亏元"].removeprefix("'")) * 100
                    == money.pop(r["账户"]),
                    "日结盈亏不符",
                )
        guard(not money, "日结漏账户")
        result["confirmed_matches"] = len(codes_held) + 1
    return result


if __name__ == "__main__":
    print(analyze())
