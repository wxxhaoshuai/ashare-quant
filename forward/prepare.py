"""Prepare one data-only signal. Admission to the paper ledger has a separate cutoff."""

import json

from forward import ARCHIVE, BENCH
from forward.clock_cn import local, now, shift, weekly
from forward.strategy import check_plan, policy
from forward.util import check, digest, read, sealed


def latest_week(dt):
    x = local(dt)
    day = x.date().isoformat()
    if x.hour < 16:
        day = shift(day, -1)
    for _ in range(12):
        if weekly(day):
            return day
        day = shift(day, -1)
    raise ValueError("找不到可用的已结束周")


def build(day, fetch=False, with_credit=True):
    from forward import credit, daily, scores

    x = now()
    check(
        weekly(day) and day + "T15:00:00" < x.isoformat(timespec="seconds")[:19],
        "只能在最后一个交易日收盘后准备新的一周",
    )
    if fetch:
        daily.build(day, download=True)
    bars, roster, meta = daily.read(day)
    close = bars[bars.date.eq(day)].set_index("code")
    frame, info = scores.score(day, bars, roster, meta)
    check(info["index_close"] == int(close.at[BENCH, "close"]), "指数价格口径不同")
    if with_credit:
        signals, cm = credit.snapshot(day, bars, frame.code.tolist(), fetch=fetch)
        fields = [
            "financing",
            "sensitivity",
            "balance_alert",
            "balance_state",
            "balance_delta",
            "buy_share",
            "share_shift",
            "high_blocks",
            "margin_buy",
        ]
        frame = frame.join(signals[fields], on="code", validate="one_to_one")
        frame["both"] = (
            frame.label.eq(1) & frame.financing.eq(1) & frame.sensitivity.eq(1)
        )
        cm.update(
            high=int(frame.financing.eq(1).sum()),
            both=int(frame.both.sum()),
            blocked=int(frame.balance_alert.sum()),
            available=True,
        )
    else:
        cm = {
            "available": False,
            "last": shift(day, -1),
            "covered": 0,
            "first": None,
            "median": None,
            "alerts": [],
            "high": None,
            "both": None,
            "blocked": None,
        }
        frame["both"] = None
    keys = [
        "code",
        "name",
        "industry",
        "close",
        "adv20",
        "active60",
        "price",
        "price_rank",
        "price_score",
        "combined",
        "combined_rank",
        "combined_score",
        "defensive",
        "defensive_rank",
        "defensive_score",
        "label",
        "up20",
        "close20",
        "turn_20",
        "volume_ratio",
        "CORR20",
        "CORD30",
        "peer",
        "industry_rank",
        "relative",
        "ep",
        "rel_part_technical",
        "rel_part_pressure",
        "rel_part_value",
        "rel_part_sector",
        "rel_part_market",
        "financing",
        "sensitivity",
        "balance_alert",
        "balance_state",
        "balance_delta",
        "buy_share",
        "share_shift",
        "high_blocks",
        "margin_buy",
        "both",
    ]
    keep = [k for k in keys if k in frame]
    # Python floats in to_dict preserve the model ordering. Nulls are explicit.
    records = (
        frame[keep]
        .astype(object)
        .where(frame[keep].notna(), None)
        .to_dict(orient="records")
    )
    observations = {row["code"]: row for row in records}
    check(
        all(
            row["close"] == int(close.at[code, "close"])
            for code, row in observations.items()
        ),
        "评分价格与日线不符",
    )
    check(not any("gain" in row for row in records), "评分不允许包含收益标签")
    amount = bars.groupby("code", sort=False).tail(20).groupby("code").amount.mean()
    marks = {
        c: {
            "close": int(close.at[c, "close"]),
            "adv20": float(amount[c]),
            "name": n,
            "industry": s,
        }
        for c, n, s in roster[["code", "name", "industry"]].itertuples(
            index=False, name=None
        )
    }
    info = json.loads(
        json.dumps(
            info, ensure_ascii=False, allow_nan=False, default=lambda a: a.item()
        )
    )
    return check_plan(
        {
            "signal": day,
            "session": shift(day),
            "policy": policy(),
            "details": info,
            "credit": cm,
            "daily": {
                k: meta[k]
                for k in (
                    "day",
                    "first",
                    "last",
                    "rows",
                    "sessions",
                    "stocks",
                    "sha256",
                    "created",
                    "official_day",
                    "membership_day",
                    "industry_day",
                    "roster_sha256",
                )
            },
            "stocks": observations,
            "marks": marks,
        }
    )


def path_for(day):
    check(weekly(day), "要求最后一个交易日")
    return ARCHIVE / "signals" / (day + ".json")


def snapshot(day, fetch=False, with_credit=True):
    path = path_for(day)
    if path.exists():
        data = read(path)
        check(digest(data["plan"]) == data["key"], "已保存的选股计划有改动")
        return check_plan(data["plan"])
    plan = build(day, fetch, with_credit)
    sealed(path, {"key": digest(plan), "plan": plan})
    return plan


def reproduce(p):
    rebuilt = build(p["signal"], False, p["credit"]["available"])
    check(
        digest(p) == digest(rebuilt), "重建的股票池、原始凭证、模型评分或约束与计划不符"
    )
    return digest(p)
