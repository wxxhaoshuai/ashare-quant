"""Phase 5. Historical public disclosures, reported earnings and pre-event expectations."""

import json
import re
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

from reconcile import checked

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHANGHAI = ZoneInfo("Asia/Shanghai")
HOME = ROOT / "surprise"
STORE = DATA / "surprise"
DB = STORE / "earnings.sqlite3"
OUT = ROOT / "artifacts" / "surprise"
START, END = "2016-01-01", "2026-12-15"
SEASONS = ("03-31", "06-30", "09-30", "12-31")
MONEY = {"元": 1, "千元": 1000, "万元": 10000, "亿元": 100000000, "百万元": 1000000}


def day(s):
    checked(
        isinstance(s, str) and date.fromisoformat(s).isoformat() == s,
        "日期需为 YYYY-MM-DD",
    )
    return s


def now():
    return datetime.now(SHANGHAI).isoformat(timespec="seconds")


def digest(raw):
    return sha256(raw).hexdigest()


def fingerprint(obj):
    return digest(
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    )


def cents(value, unit="元"):
    """Signed integer fen. No binary float rounding for source amounts."""
    if value is None:
        return None
    checked(unit in MONEY and not isinstance(value, bool), "未知金额单位")
    n = Decimal(str(value)) * (100 * MONEY[unit])
    checked(n.is_finite() and abs(n) < 2**62, "金额超界")
    return int(n.to_integral_value())


def tickers():
    codes = sorted(
        {
            code[3:]
            for row in json.loads((DATA / "universe.json").read_bytes())
            for code in row["codes"]
        }
    )
    checked(
        codes and all(re.fullmatch(r"[036]\d{5}", c) for c in codes), "成分股代码异常"
    )
    return codes
