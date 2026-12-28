"""Cumulative results from the frozen financial feed, strictly before each weekly signal."""

import re
from collections import defaultdict
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from growth.design import load
from ingest import sha
from quality import LOCK
from quality.snapshot import SAVED_DB, SAVED_RECORD
from reconcile import checked
from surprise.database import connect

FLOOR_FEN = 100_000_000 * 100
FIELDS = ("fin_lag", "profit_delta", "revenue_growth", "margin_delta")
TICKER = re.compile(r"(?:sh\.6|sz\.[03])[0-9]{5}")
ACTUALS = """
SELECT code,period,date,known_day,low,high,revenue
FROM financial
WHERE kind='actual' AND known_day < ?
ORDER BY code,known_day,period
"""


class Report(NamedTuple):
    period: date
    known: str
    profit: int | None
    revenue: int | None


def _frozen():
    checked(sha(SAVED_RECORD) == load(LOCK)["source"], "基本面来源快照指纹不符")
    checked(sha(SAVED_DB) == load(SAVED_RECORD)["db_sha256"], "基本面历史库指纹不符")
    return SAVED_DB


def _date(text):
    checked(isinstance(text, str), "日期应为 YYYY-MM-DD")
    result = date.fromisoformat(text)
    checked(result.isoformat() == text, "日期应为 YYYY-MM-DD")
    return result


def _history(path, last, requested):
    records = defaultdict(list)
    seen = set()
    with closing(connect(path)) as db:
        for code, period, published, known, low, high, revenue in db.execute(
            ACTUALS, (last,)
        ):
            if code not in requested:
                continue
            end = _date(period)
            checked(
                period[5:] in {"03-31", "06-30", "09-30", "12-31"}
                and end <= _date(published) <= _date(known),
                "财报期末或可用日期异常",
            )
            checked((code, period) not in seen, "同公司同报告期出现重复正式业绩")
            seen.add((code, period))
            checked(
                low == high
                and all(x is None or isinstance(x, int) for x in (low, high, revenue)),
                "正式业绩金额应为整数分或缺失",
            )
            records[code].append(Report(end, known, low, revenue))
    return records


def fundamentals(rows, db_path=None):
    """Return the latest publicly usable quarter and its exact year-ago comparison.

    The database stores signed integer fen. A late older filing can supply the
    comparison, but must never replace a more recent reporting period. No
    fallback to another quarter, publication date, or a future revision.
    """
    checked(
        isinstance(rows, pd.DataFrame)
        and rows.columns.is_unique
        and {"code", "signal"} <= set(rows.columns),
        "基本面输入需包含唯一的 code 和 signal 列",
    )
    requested = defaultdict(list)
    dates = {}
    for i, (code, signal) in enumerate(zip(rows["code"], rows["signal"], strict=True)):
        checked(isinstance(code, str) and TICKER.fullmatch(code), "无效的历史 A 股代码")
        checked(isinstance(signal, str), "信号日期应为 YYYY-MM-DD")
        if signal not in dates:
            dates[signal] = _date(signal)
        requested[code[3:]].append((signal, i))

    path = _frozen() if db_path is None else Path(db_path)
    history = _history(path, max(dates), requested) if dates else {}
    periods = np.full(len(rows), "", dtype=object)
    known = np.full(len(rows), "", dtype=object)
    lag, profit, growth, margin = np.full((4, len(rows)), np.nan)
    for code, requests in requested.items():
        timeline = history.get(code, ())
        visible = {}
        latest = None
        cursor = 0
        for signal, i in sorted(requests):
            # Only advance past records already known before the signal.
            while cursor < len(timeline) and timeline[cursor].known < signal:
                report = timeline[cursor]
                visible[report.period] = report
                if latest is None or latest.period < report.period:
                    latest = report
                cursor += 1
            if latest is None:
                continue
            days = (dates[signal] - latest.period).days
            if days > 365:
                continue
            periods[i] = latest.period.isoformat()
            known[i] = latest.known
            lag[i] = days
            prior = visible.get(latest.period.replace(year=latest.period.year - 1))
            if prior is None:
                continue
            known[i] = max(latest.known, prior.known)
            p, q = latest.profit, prior.profit
            r, s = latest.revenue, prior.revenue
            if p is not None and q is not None:
                profit[i] = (p - q) / max(abs(q), FLOOR_FEN)
            if r is not None and s is not None and s > 0:
                growth[i] = (r - s) / s
                if r > 0 and p is not None and q is not None:
                    margin[i] = p / r - q / s
    return pd.DataFrame(
        {
            "fin_period": periods,
            "fin_known": known,
            **dict(zip(FIELDS, (lag, profit, growth, margin), strict=True)),
        },
        index=rows.index,
    )
