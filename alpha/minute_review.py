"""Post-collection quality evidence. No future prices, labels or score changes."""

import json
from decimal import Decimal

import pandas as pd

from alpha import DATA, ROOT, minute_factors, minute_source, storage
from alpha.common import guard, read, sha

DAY = "2025-02-14"
ISSUE = DATA / "quality" / "paired-2025-02-14"
SEAL = "670796763023ea9ddd315a732b5134396c6b158502578a78be95f9ca1eff15ee"
REASONS = {
    "missing": "整日缺失",
    "count": "根数不齐",
    "clock": "时点",
    "nonfinite": "数值缺失",
    "price": "价格格式",
    "range": "分时高低",
    "volume_amount": "量额非法",
    "too_few_trades": "有成交的时段不足",
    "daily_close": "日收盘",
    "daily_range": "日高低",
    "daily_volume": "日成交量",
    "daily_amount": "日成交额",
    "daily_vwap": "全天均价",
    "bar_notional": "单根量额",
}


def daily_check(content, code, daily):
    """Compare independent rounded quotation to the stock-day in the daily archive."""
    raw = json.loads(content.decode("gb18030"))
    guard(
        len(raw) == 1 and raw[0]["code"] == "cn_" + code[3:] and raw[0]["status"] == 0,
        "独立日线证券不符",
    )
    quotes = raw[0]["hq"]
    guard(
        [q[0] for q in quotes] == ["2025-02-17", DAY, "2025-02-13"], "独立日线日期不符"
    )
    row = quotes[1]
    for i, key in [(1, "open"), (2, "close"), (5, "low"), (6, "high")]:
        guard(Decimal(row[i]) * 100 == int(daily[key]), "日线价格不符")
    volume_gap = int(row[7]) * 100 - int(daily.volume)
    amount_gap = Decimal(row[8]) * 10000 - Decimal(str(daily.amount))
    guard(abs(volume_gap) <= 50, "辅助日线成交量不符")
    return {
        "other_lots": int(row[7]),
        "other_wan": float(row[8]),
        "other_close": float(row[2]),
        "other_shares_delta": volume_gap,
        "other_yuan_delta": float(amount_gap),
        "amount_rounded_match": bool(abs(amount_gap) <= 50),
    }


def compare(audit):
    guard(sha(ISSUE / "complete.json") == SEAL, "分时诊断原件变化")
    storage.confirm(ISSUE, {"classification": "spot_check", "day": DAY})
    proof = read(ISSUE / "record.json")
    path = ROOT / "data/all/bars.parquet"
    guard(sha(path) == proof["bars"], "三方行情日线变化")
    daily = pd.read_parquet(path, filters=[("date", "=", DAY)]).set_index("code")
    subset = audit[audit.signal == DAY].set_index("code")
    year = audit[audit.signal.str.startswith("2025-")]
    rates = year.reason.eq("ok").groupby(year.signal).mean()
    guard(rates.idxmin() == DAY, "2025 年分时最低覆盖日变化")
    results = []
    for q in proof["quotes"]:
        code = q["code"]
        other = ISSUE / q["file"]
        guard(sha(other) == q["sha256"], "辅助行情原件变化")
        raw = minute_source.BASE / q["raw"]["file"]
        guard(
            sha(raw) == q["raw"]["sha256"]
            and sha(raw.with_suffix(".json")) == q["raw"]["receipt"],
            "分钟原件或收据变化",
        )
        series = minute_source.read_source(raw)
        f = series[series.date == DAY]
        guard(
            len(f) == 48
            and f.code.eq(code).all()
            and f.adjustflag.eq("3").all()
            and f.time.tolist()
            == [DAY.replace("-", "") + k for k in minute_factors.ENDS],
            "分钟记录时点或复权变化",
        )
        r = daily.loc[code]
        check = daily_check(other.read_bytes(), code, r)
        volume = sum(int(Decimal(x)) for x in f.volume)
        close = int(Decimal(f.close.iat[-1]) * 100)
        a = subset.loc[code]
        reason = "daily_close" if close != r.close else "daily_volume"
        guard(
            a.reason == reason
            and volume - r.volume == a.volume_delta
            and (
                reason == "daily_close"
                or abs(volume - r.volume) > max(50, minute_factors.TOLERANCE * r.volume)
            )
            and a[list(minute_factors.FACTORS)].isna().all(),
            "分时原件差异或排除结果不符",
        )
        bucket = subset[
            subset.index.str.startswith(code[:2]) & subset.reason.eq(reason)
        ]
        guard(code == bucket.index.min(), "不是预定类别中代码最小的样本")
        results.append(
            {
                "code": code,
                "reason": reason,
                "volume": volume,
                "daily_volume": int(r.volume),
                "amount": float(sum(Decimal(v) for v in f.amount)),
                "daily_amount": float(r.amount),
                "close": close / 100,
                "daily_close": int(r.close) / 100,
                "url": q["url"],
                **check,
            }
        )
    return {
        "day": DAY,
        "eligible": len(subset),
        "approved": int(subset.reason.eq("ok").sum()),
        "examples": results,
    }


def coverage(audit):
    guard(set(audit.reason).issubset(set(REASONS) | {"ok"}), "未识别的分时数据状态")
    bad = audit[~audit.reason.eq("ok")]
    guard(
        bad[list(minute_factors.FACTORS)].isna().all().all() and not bad.strict.any(),
        "被排除的分时原件参与评分",
    )
    z = audit.assign(
        market=audit.code.str[:2],
        accepted=audit.reason.eq("ok"),
        year=audit.signal.str[:4],
    )

    def roll(keys):
        tab = z.groupby(keys, sort=True).agg(
            rows=("code", "size"),
            valid=("accepted", "sum"),
            strict=("strict", "sum"),
            rate=("accepted", "mean"),
        )
        return tab.join(
            pd.crosstab([z[k] for k in keys], z.reason).drop(
                columns="ok", errors="ignore"
            )
        ).reset_index()

    markets = roll(["signal", "market"])
    annual = roll(["year"])
    weekly = z.groupby("signal").accepted.mean()
    annual["insufficient"] = [
        int((weekly[weekly.index.str.startswith(year)] < 0.8).sum())
        for year in annual.year
    ]
    annual["weeks"] = [
        int(weekly.index.str.startswith(year).sum()) for year in annual.year
    ]
    guard(
        annual.rows.sum() == len(audit)
        and annual.valid.sum() == len(audit) - len(bad)
        and markets.rows.sum() == len(audit),
        "分期分时数据不符",
    )
    names = {
        "market": "市场",
        "signal": "信号日",
        "rows": "股数",
        "valid": "通过",
        "strict": "开高低收精确一致",
        "rate": "通过比例",
    }
    markets.rename(columns={**names, **REASONS}, inplace=True)
    excluded = bad[
        [
            "signal",
            "code",
            "rows",
            "reason",
            "volume_delta",
            "amount_delta",
            "volume_fraction",
            "amount_fraction",
        ]
    ].copy()
    excluded["reason"] = excluded.reason.map(REASONS)
    excluded.rename(
        columns={
            "code": "证券",
            "signal": "信号日",
            "rows": "五分钟根数",
            "reason": "首个不符项目",
            "volume_delta": "成交量差股",
            "amount_delta": "成交额差元",
            "volume_fraction": "量差比例",
            "amount_fraction": "额差比例",
        },
        inplace=True,
    )
    return annual.to_dict("records"), markets, excluded


def review(meta):
    path = ROOT / meta["audit_file"]
    guard(sha(path) == meta["sha256"], "分时核对文件变化")
    z = pd.read_parquet(path)
    sample = compare(z)
    sample["years"], markets, excluded = coverage(z)
    guard(
        len(excluded) == meta["rejected"]
        and sum(y["insufficient"] for y in sample["years"])
        == meta["weeks_below_80pct"],
        "分时汇总复核不符",
    )
    return sample, markets, excluded
