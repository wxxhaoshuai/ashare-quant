"""One pass over closing prices. A confirmation never revises the earlier labels."""

from calendar import monthrange
from datetime import date

from alpha.common import guard


def after_two(d):
    shift = d.month + 2
    y, m = d.year + int(shift > 12), ((shift - 1) % 12) + 1
    return date(y, m, min(d.day, monthrange(y, m)[1]))


def turn_line(current, extreme):
    if current == "bear":
        return (6 * extreme + 4) // 5
    if current == "bull":
        return 4 * extreme // 5
    raise ValueError("尚无已确认周期")


def scan(days, closes):
    """Prices and threshold tests use integer hundredths of an index point.

    The two-month condition refers to time since the extreme. Only after a
    confirmation do we start tracking the extreme for the reverse direction.
    Repeated equal closes keep the first date that reached the extreme.
    """
    guard(len(days) == len(closes) > 0, "缺日线")
    dates = [date.fromisoformat(d) for d in days]
    guard(
        all(str(d) == raw for d, raw in zip(dates, days, strict=True))
        and dates == sorted(set(dates))
        and all(type(c) is int and c > 0 for c in closes),
        "交易日期或收盘点位不合法",
    )
    state = "waiting"
    anchor = confirm = None
    high = low = 0
    rows = []
    sums = [0]
    for i, (d, p) in enumerate(zip(dates, closes, strict=True)):
        sums.append(sums[-1] + p)
        if p > closes[high]:
            high = i
        if p < closes[low]:
            low = i
        falling = 5 * p <= 4 * closes[high] and d >= after_two(dates[high])
        rising = 5 * p >= 6 * closes[low] and d >= after_two(dates[low])
        # Only the initial unconfirmed range could contain both. Use the newer leg.
        if state == "waiting" and rising and falling:
            rising, falling = low > high, high > low
        if state != "bear" and falling:
            state, anchor, confirm = "bear", high, i
            high = low = i
        elif state != "bull" and rising:
            state, anchor, confirm = "bull", low, i
            high = low = i
        a = max(0, i - 59)
        h = max(range(a, i + 1), key=closes.__getitem__)
        row = {
            "day": days[i],
            "close": p,
            "state": state,
            "r20": p / closes[i - 20] - 1 if i >= 20 else None,
            "high60": closes[h] if i >= 59 else None,
            "day60": days[h] if i >= 59 else None,
            "dd60": p / closes[h] - 1 if i >= 59 else None,
            "ma200": (sums[-1] - sums[-201]) / 200 if i >= 199 else None,
            "anchor": None,
            "base": None,
            "confirm": None,
            "move": None,
            "extreme": None,
            "pivot": None,
            "reverse": None,
            "boundary": None,
            "mature": None,
            "level_ok": None,
            "time_ok": None,
        }
        if confirm is not None:
            j = low if state == "bear" else high
            line = turn_line(state, closes[j])
            row.update(
                anchor=days[anchor],
                base=closes[anchor],
                confirm=days[confirm],
                move=p / closes[anchor] - 1,
                extreme=closes[j],
                pivot=days[j],
                reverse=p / closes[j] - 1,
                boundary=line,
                mature=str(after_two(dates[j])),
                level_ok=(p >= line if state == "bear" else p <= line),
                time_ok=d >= after_two(dates[j]),
            )
        rows.append(row)
    return rows
