"""Read-only, label-free reconstitution of the sealed 25 December cross-section.

The next session is metadata. Never extend the panel into it or open the simulator
database. Original scores are observations, not a reason to refit or rerank.
"""

import numpy as np
import pandas as pd

from alpha import OLD, PLAN, ROOT, panel
from alpha.common import digest, guard, sha
from alpha.common import read as load
from alpha.daily import BASE
from flow import margin
from flow.credit import measure
from forward import daily, scores
from forward.strategy import choose

DAY = "2026-12-25"
EXECUTE = "2026-12-28"
SIGNAL = ROOT / "artifacts/forward/signals" / (DAY + ".json")
SIGNAL_KEY = "0b9e80567096c06912e28bfd0d874bb850640f243a037a260ef72eb68a29f126"
# Hash of the 20 codes in the 12/25 stock export, ordered by price rank.
# Do not read a mutable current report (or any account records) on future runs.
TARGETS_KEY = "1a2f2a137f848313917011d506b241352e13e3eee2645c5e28ca521f54562df2"
RECEIPT = ROOT / "data/forward/financing" / DAY / "receipt.json"
MANIFEST = ROOT / "data/forward/daily" / DAY / "manifest.json"


def _signal():
    cfg, protocol = load(PLAN), load(panel.PROTOCOL)
    guard(
        protocol["plan"] == cfg
        and protocol["plan_sha256"] == sha(PLAN)
        and cfg["research_only"]
        and not cfg["trade"]
        and cfg["base"] == list(BASE),
        "因子研究方案与封存记录不同",
    )
    record = load(SIGNAL)
    plan = record["plan"]
    details = plan["details"]
    guard(
        record["key"] == SIGNAL_KEY == digest(plan)
        and plan["signal"] == details["day"] == DAY
        and plan["session"] == EXECUTE
        and details["last_label"] <= details["fit"] == scores.FIT < DAY
        and plan["policy"]["paper_only"]
        and plan["credit"]["available"]
        and plan["credit"]["last"] < DAY,
        "模拟信号或时点不符",
    )
    for path in (MANIFEST, OLD / "completed.json"):
        guard(sha(path) == cfg["upstream"][str(path.relative_to(ROOT))], "上游凭证变化")
    model = scores._models(DAY)["price"]
    guard(
        all(model[k] == v for k, v in details["models"]["price"].items()),
        "原价量模型不符",
    )
    return plan


def _additional(bars, rows):
    """The two base fields absent from the sealed signal get an independent check."""
    x = bars.loc[bars.code.isin(rows.code)].sort_values(["code", "date"])
    turnover = x.turn.where(x.tradestatus).groupby(x.code)
    means = []
    for n, minimum in [(5, 4), (60, 58)]:
        recent = turnover.tail(n)
        groups = recent.groupby(x.code)
        means.append(groups.mean().where(groups.count() >= minimum))
    ratio = means[0] / means[1].where(means[1].abs() > 1e-12)
    win = x.groupby("code").tail(20)
    position = np.sign(2 * win.close - win.high - win.low)
    move = np.sign(win.close - win.preclose)
    vote = position.where(position == move, 0).where(win.tradestatus)
    agreement = vote.groupby(win.code).mean()
    for col, expected in [("turn_ratio", ratio), ("agreement", agreement)]:
        guard(
            np.allclose(
                rows[col],
                expected.loc[rows.code],
                atol=1e-13,
                rtol=1e-13,
                equal_nan=True,
            ),
            "附加原始因子复算不符 " + col,
        )


def _panel(plan):
    bars, roster, info = daily.read(DAY)
    guard(
        all(info[k] == v for k, v in plan["daily"].items()),
        "日线与封存信号不符",
    )
    # Reuse the causal prefix for adjusted volume, without any future returns.
    context = scores._context(
        *scores._validate(DAY, bars, roster, info), roster, info["industry_day"]
    )
    p = context.panel
    frame, _ = scores._features(context, roster.set_index("code").name)
    stocks = plan["stocks"]
    guard(
        p.days[-1] == DAY
        and len(p.days) >= 121
        and len(frame) == len(stocks) == 300
        and frame.code.tolist() == sorted(stocks)
        and frame.signal.eq(DAY).all()
        and frame.state.eq(plan["details"]["regime"]).all(),
        "点时截面与信号错位",
    )
    original = pd.DataFrame([stocks[c] for c in frame.code])
    for col in ["code", "close", "industry", "name", "label"]:
        guard(np.array_equal(frame[col], original[col]), "原信号不一致 " + col)
    for col in BASE:
        if col not in ("turn_ratio", "agreement"):
            guard(
                np.array_equal(frame[col], original[col], equal_nan=True),
                "因子不一致 " + col,
            )
    _additional(bars, frame)
    frame["price"] = original.price
    guard(np.isfinite(frame.price).all(), "原价量分缺失")
    frame["t"] = p.t[DAY]
    frame["j"] = frame.code.map(p.j)
    frame["execute"] = EXECUTE
    frame["sample"] = "live"
    return p, frame[panel.META + list(BASE)].copy(), original


def _credit(p, original, credit):
    """Parse existing exchange originals. No fetch or receipt-creation fallback."""
    dates = p.days[-22:-1]
    guard(
        RECEIPT.is_file()
        and sha(RECEIPT) == credit["sha256"]
        and dates[1] == credit["first"]
        and dates[-1] == credit["last"] < DAY,
        "融资凭证缺失、变化或时点不符",
    )
    receipt = load(RECEIPT)
    files = margin.resources(dates, fetch=False)
    values, raw = margin.normalized(dates)
    guard(
        margin.metadata(files, dates, values, raw) == receipt
        and values.date.unique().tolist() == dates
        and len(values) == credit["rows"]
        and not values.duplicated(["date", "code"]).any(),
        "交易所原件与融资凭证不符",
    )
    observed, scope, _ = measure(p, DAY, original.code.tolist(), values, receipt)
    guard(
        scope["matched"] == credit["covered"]
        and scope["alerts"] == credit["alerts"]
        and scope["affected"] == credit["blocked"],
        "融资可比范围不符",
    )
    for col in (
        "financing",
        "sensitivity",
        "buy_share",
        "balance_alert",
        "balance_state",
        "balance_delta",
    ):
        guard(
            np.array_equal(observed[col], original[col], equal_nan=True),
            "融资原件与信号不符 " + col,
        )
    return values, receipt


def read():
    """Return Panel, raw META + base factors, 21 exchange dates, and JSON evidence."""
    plan = _signal()
    p, rows, original = _panel(plan)
    values, receipt = _credit(p, original, plan["credit"])
    selected = choose(plan["stocks"], "price", set(), plan["policy"])
    guard(len(selected) == 20 and digest(selected) == TARGETS_KEY, "原价量观察名单变化")
    sources = [
        PLAN,
        panel.PROTOCOL,
        SIGNAL,
        MANIFEST,
        RECEIPT,
        ROOT / "data/all/bars.parquet",
        OLD / "completed.json",
        OLD / "fits.json",
        OLD / "models" / plan["details"]["models"]["price"]["model"],
    ]
    meta = {
        "signal": DAY,
        "execute": EXECUTE,
        "sample": "live",
        "key": SIGNAL_KEY,
        "state": plan["details"]["regime"],
        "eligible": len(rows),
        "fit": plan["details"]["fit"],
        "last_label": plan["details"]["last_label"],
        "daily": plan["daily"],
        "price_selected": selected,
        "credit": plan["credit"],
        "summary": receipt["summary"],
        "detail_alert_yuan": receipt["detail_alert_yuan"],
        "sources": {str(path.relative_to(ROOT)): sha(path) for path in sources},
        "constraints": [
            "仅复核已封存的周末截面。下个交易日为计划日期，不含未来交易、收益或标签。",
            "20只为原价量组目标名单，含不足一手的目标。未读取模拟账户或推断成交。",
            "融资买入仅截至信号日前一个交易日。首日仅供余额比较，缺失不补零，余额核对异常不推断净增加。",
        ],
    }
    return p, rows, values, meta
