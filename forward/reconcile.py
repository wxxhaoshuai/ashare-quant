"""Catch up missed closes with dated evidence only. No fill, intraday tick, or reconstructed NAV."""

from forward import BENCH
from forward.clock_cn import iso, now, phase, shift, trading
from forward.execution import control, observe_risk, value
from forward.metrics import close_summary
from forward.util import check
from ledger import price_limits


def needed(s):
    return sorted({BENCH} | {c for b in s["books"].values() for c in b["positions"]})


def through(dt):
    day = iso(dt)[:10]
    return day if phase(dt) == "after" else shift(day, -1)


def reconcile(s, item, at):
    received = iso(at)
    day = item["day"]
    check(
        received >= s["asof"] and trading(day) and received[:19] >= day + "T15:00:00",
        "不得在收盘前或倒退时钟补核",
    )
    check(
        day >= s["session"] and s["confirmed"]["day"] == shift(day, -1),
        "只能依次补核尚未确认的交易日",
    )
    check(
        item["source"] in {"BaoStock/daily", "BaoStock/close_data"}
        and len(item["sha256"]) == 64
        and set(item["sha256"]) <= set("0123456789abcdef"),
        "未核对日线原件",
    )
    prices = item["prices"]
    check(set(prices) == set(needed(s)), "补核证券与持仓不一致")
    for c, q in prices.items():
        prev, last = q["prev"], q["last"]
        check(type(prev) is type(last) is int and min(prev, last) > 0, "价格精度错误")
        base = s["confirmed"]["prices"][c]
        check(
            abs(prev - base) <= int(c == BENCH),
            "前收价跳变，无法排除除权或分红，保留冻结 " + c,
        )
        if c != BENCH:
            lo, hi = price_limits(c, day, prev, False)
            check(lo <= last <= hi, "日线超出通常价格范围 " + c)
        close = s["end_prices"].get(c)
        if close and close["day"] == day:
            check(
                abs(close["last"] - last) <= int(c == BENCH), "盘后与日线存在差异 " + c
            )
    control(s, at, "restart")
    for c, q in prices.items():
        if s["end_prices"].get(c, {}).get("day", "") <= day:
            s["end_prices"][c] = {
                **q,
                "day": day,
                "stamp": day,
                "source": item["source"],
            }
        hold = s["holds"].get(c, "")
        if hold and (
            hold[:10] <= day
            or (hold.startswith(shift(day) + " ") and "前一交易日收盘缺失" in hold)
        ):
            del s["holds"][c]
    s["confirmed"] = {
        "day": day,
        "source": item["source"],
        "prices": {c: q["last"] for c, q in prices.items()},
    }
    s["reconciled"] = {
        "day": day,
        "received": received,
        "source": item["source"],
        "sha256": item["sha256"],
    }
    # When an actual later intraday observation exists, leave it untouched. A new
    # live sample is required before resuming any live mark or quoting readiness.
    if s["day"] is None or s["day"] <= day:
        for b in s["books"].values():
            if s["day"] != day:
                b["reference"] = b["equity"]
            for c, pos in b["positions"].items():
                if day > s["session"]:
                    pos["locked"] = 0
                pos.update(mark=prices[c]["last"], mark_at=day)
            b.update(ready=True, blocked=[])
            value(b, received, s["start"])
        if s["day"] != day:
            s.update(seen={}, bad={}, problems=[])
        s.update(daily_close=day, day=day)
    else:
        # A late confirmation must still count towards risk. Do not overwrite a
        # subsequent day's positions or intraday history with that earlier price.
        for b in s["books"].values():
            close_value = b["cash"] + sum(
                pos["qty"] * prices[c]["last"] for c, pos in b["positions"].items()
            )
            observe_risk(b, close_value, received, s["start"])
    close_summary(s, received)
    return s


def recover(db, *, fetch=False):
    from forward.close_data import verified_close

    until = through(now())
    done = []
    while True:
        s = db.state()
        if s["confirmed"]["day"] >= until:
            return done
        day = shift(s["confirmed"]["day"])
        item = verified_close(day, needed(s), fetch=fetch)
        db.append("reconcile", item, expected=s["key"])
        done.append(day)
