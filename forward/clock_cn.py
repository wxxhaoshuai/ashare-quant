"""Closed dates from the two exchanges. Unknown dates fail closed."""

from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

CN = timezone(timedelta(hours=8))
FIRST = date(2026, 1, 1)
LAST = date(2027, 12, 31)
HOLIDAYS = {
    2026: (
        (101, 103),
        (215, 223),
        (404, 406),
        (501, 505),
        (619, 621),
        (925, 927),
        (1001, 1007),
    ),
    2027: (
        (101, 103),
        (205, 213),
        (403, 405),
        (501, 505),
        (609, 609),
        (915, 915),
        (1001, 1007),
    ),
}
SOURCES = [
    "https://www.sse.com.cn/disclosure/announcement/general/c/c_20251222_10802507.shtml",
    "https://www.sse.com.cn/disclosure/announcement/general/c/c_20261223_10841920.shtml",
    "https://www.szse.cn/English/services/trading/calendar/",
    "https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml",
    "https://www.szse.cn/lawrules/rule/trade/current/t20260424_620190.html",
]


def now():
    return datetime.now(CN)


def local(dt):
    if not isinstance(dt, datetime) or dt.utcoffset() is None:
        raise ValueError("时间缺少时区")
    return dt.astimezone(CN)


def iso(dt):
    return local(dt).isoformat(timespec="seconds")


def parse(s):
    return local(datetime.fromisoformat(s))


def date_of(day):
    d = date.fromisoformat(day)
    if d.isoformat() != day or not FIRST <= d <= LAST:
        raise ValueError("交易日历仅核准至 2027 年末")
    return d


@lru_cache(maxsize=800)
def trading(day):
    d = date_of(day)
    number = d.month * 100 + d.day
    return d.weekday() < 5 and not any(a <= number <= b for a, b in HOLIDAYS[d.year])


def shift(day, n=1):
    d = date_of(day)
    for _ in range(abs(n)):
        while True:
            d += timedelta(days=1 if n > 0 else -1)
            if trading(d.isoformat()):
                break
    return d.isoformat()


def weekly(day):
    return (
        trading(day)
        and date_of(day).isocalendar()[:2] != date_of(shift(day)).isocalendar()[:2]
    )


def phase(dt):
    x = local(dt)
    if not FIRST <= x.date() <= LAST:
        return "unknown"
    if not trading(x.date().isoformat()):
        return "closed"
    t = x.hour * 100 + x.minute
    if t < 915:
        return "pre"
    if t < 930:
        return "auction"
    if t < 1130:
        return "am"
    if t < 1300:
        return "break"
    if t < 1457:
        return "pm"
    if t < 1500:
        return "closing"
    return "after"


LIVE = {"am", "pm"}
PHASE = {
    "pre": "开盘前",
    "auction": "开盘前观察",
    "am": "上午连续竞价",
    "break": "午间休市",
    "pm": "下午连续竞价",
    "closing": "收盘集合竞价",
    "after": "已收盘",
    "closed": "休市",
    "unknown": "交易日历待更新",
}


def upcoming(dt):
    x = local(dt)
    if phase(x) == "unknown":
        return None
    day = x.date().isoformat()
    if phase(x) in {"closed", "after", "closing"}:
        try:
            day = shift(day)
        except ValueError:
            return None
    return day
