"""Point-in-time inputs for the offline allocation study. No ledger or live service.

The execution pool can include already announced index changes. Breadth always
uses the constituents on the signal date. Row IDs t and j are panel-local.
"""

from math import fsum, isclose, sqrt
from pathlib import Path
from statistics import stdev

import numpy as np
import pandas as pd

from alpha.common import digest, guard, read, sha
from features import Market, weekly_indices
from flow import OUT, archive
from flow.accounts import FIELDS
from forward import ARCHIVE, daily, scores
from growth.inputs import market
from growth.model import score_times
from growth.study import INDEX
from ingest import ROOT
from regime import RULES
from regime.state import observe

DAY = "2026-12-25"
SIGNAL = ARCHIVE / "signals" / f"{DAY}.json"
FIT = OUT / "fits.json"
FLOW = OUT / "completed.json"
FLOW_SHA = "e898a750353e737649eb7edd121a7444ed8a0d451207ff4369317ceb6fd5be8c"
SIGNAL_KEY = "0b9e80567096c06912e28bfd0d874bb850640f243a037a260ef72eb68a29f126"
METRICS = ["gap", "change", "breadth", "drop", "vol"]
OBSERVED = [*FIELDS, "sample", "price", "combined", "state", *METRICS]
COLUMNS = [*OBSERVED, "defensive", "leader"]


def _reference():
    """Follow both archive manifests down to the individual score files."""
    guard(
        sha(FLOW) == FLOW_SHA and sha(FIT) == read(FLOW)["files"]["fits.json"],
        "六期模型凭证变化",
    )
    fit = read(FIT)
    guard(
        sha(INDEX) == fit["inputs"]["files"]["artifacts/growth/completed.json"]
        and sha(OUT / "scores.parquet") == fit["sha256"],
        "历史评分来源变化",
    )
    growth = read(INDEX)
    path = INDEX.parent / growth["id"][:20] / "scores.parquet"
    guard(sha(path) == growth["files"][path.name], "二期冻结评分变化")
    return path


def _plan():
    item = read(SIGNAL)
    plan = item["plan"]
    guard(
        digest(plan) == item["key"] == SIGNAL_KEY
        and plan["signal"] == DAY
        and plan["daily"]["sha256"] == sha(daily.BASE / DAY / "manifest.json"),
        "观察日或封存信号变化",
    )
    return plan


def inputs():
    """Relative paths for the registration. Manifests pin the raw data below them."""
    _plan()
    paths = {
        Path(__file__).resolve(),
        _reference(),
        SIGNAL,
        FLOW,
        FIT,
        OUT / "scores.parquet",
        daily.BASE / DAY / "manifest.json",
        *(ROOT / name for name in read(FIT)["inputs"]["files"]),
        *(OUT / "models" / f"{key}-{scores.FIT}.txt" for key in scores.ARMS),
        *(
            ROOT / name
            for name in (
                "alpha/common.py",
                "forward/scores.py",
                "forward/daily.py",
                "forward/clock_cn.py",
                "flow/archive.py",
                "flow/accounts.py",
                "experiment.json",
                "data/dev/manifest.json",
                "growth/design.py",
                "growth/plan.json",
                "artifacts/growth/registration.json",
            )
        ),
    }
    return archive.fingerprints(sorted(paths))


def _styles(panel, t, j):
    """Only 121 known closes per stock. Preserve both V2 price units for exact ties."""
    guard(
        120 <= t < len(panel.c)
        and len(j) == len(set(j))
        and min(j) >= 0
        and max(j) < panel.c.shape[1],
        "风格评分窗口无效",
    )
    ix = (slice(t - 120, t + 1), j)
    fen = (panel.c[ix] * panel.factor[ix]).T
    guard(np.isfinite(fen).all() and (fen > 0).all(), "风格评分价格缺失")
    # features.blocks uses adjusted yuan. growth.model.extras uses adjusted fen.
    yuan = fen / 100
    risk = (yuan[:, -60:] / yuan[:, -61:-1] - 1).std(axis=1, ddof=1)
    downside = np.minimum(fen[:, -60:] / fen[:, -61:-1] - 1, 0)

    def rank(x, ascending=True):
        return (
            pd.Series(x)
            .rank(method="average", pct=True, ascending=ascending)
            .to_numpy()
        )

    medium = rank(yuan[:, -21] / yuan[:, 0] - 1)
    strength = rank(yuan[:, -1] / yuan[:, -61] - 1)
    high = rank(fen[:, -1] / fen[:, -120:].max(axis=1))
    low = rank(np.sqrt(np.square(downside).mean(axis=1)), False)
    defensive = 0.60 * rank(risk, False) + 0.40 * medium
    leader = 0.35 * medium + 0.25 * strength + 0.20 * high + 0.20 * low
    return np.column_stack([defensive, leader])


def _independent(m, t):
    """Second calculation of the registered regime, without using model predictions."""
    day, p = m.days[t], m.panel
    ids = p.eligible(t, m.universe.members(day, day), m.cfg)
    guard(t >= 120 and 200 <= len(ids) <= 300, "市场状态覆盖不足")
    ix = (slice(t - 59, t + 1), ids)
    close = p.c[ix] * p.factor[ix]
    breadth = int((close[-1] > (1 + 1e-12) * close.mean(axis=0)).sum()) / len(ids)
    index = m.index["000300"].loc[m.days[t - 119 : t + 1]].tolist()
    gap = index[-1] / (fsum(index) / 120) - 1
    change = index[-1] / index[-21] - 1
    drop = 1 - index[-1] / max(index[-60:])
    vol = sqrt(244) * stdev(index[i] / index[i - 1] - 1 for i in range(-20, 0))
    values = {
        "gap": gap,
        "change": change,
        "breadth": breadth,
        "drop": drop,
        "vol": vol,
    }
    g, r, b, d, v = (round(values[k], 12) for k in METRICS)
    if d >= 0.10 or (r <= -0.05 and v >= 0.30):
        state = "stress"
    elif g > 0 and r > 0 and b >= 0.60:
        state = "rise"
    elif g < 0 and r < 0 and b <= 0.40:
        state = "fall"
    else:
        state = "mixed"
    return {**values, "state": state}


def _rebuild(m, rows, times, *, snapshot=False):
    """No stock or price data after t. Only the next trading date is consulted."""
    guard(
        rows.columns.tolist() == OBSERVED
        and not rows.empty
        and not rows.isna().any().any()
        and rows.t.is_monotonic_increasing
        and rows.t.unique().tolist() == times
        and not rows.duplicated(["t", "j"]).any(),
        "候选周历、字段或股票重复",
    )
    p, rule = m.panel, read(RULES)
    styles = []
    for t, week in rows.groupby("t", sort=False):
        day = m.days[t]
        execution = "" if snapshot else m.days[t + 1]
        ids = p.eligible(t, m.universe.members(execution or day, day), m.cfg)
        sectors = m.sectors[max(m.sectors)] if snapshot else m.industry(day)
        guard(
            week.signal.eq(day).all()
            and week.execute.eq(execution).all()
            and np.array_equal(ids, week.j)
            and np.array_equal(p.codes[ids], week.code)
            and week.industry.eq(week.code.map(sectors)).all(),
            "日期、候选名单或行业变化 " + day,
        )
        expected = observe(m, day, rule)
        other = _independent(m, t)
        guard(
            expected["state"] == other["state"]
            and week.state.eq(other["state"]).all()
            and all(
                isclose(expected[k], other[k], rel_tol=0, abs_tol=1e-12)
                and week[k].eq(expected[k]).all()
                for k in METRICS
            ),
            "市场状态复算不符 " + day,
        )
        styles.append(_styles(p, t, ids))
    out = rows.copy()
    out[["defensive", "leader"]] = np.vstack(styles)
    guard(
        np.isfinite(out[["leader", "defensive", "price", "combined"]]).all().all(),
        "存在无效分数",
    )
    return out


def history():
    """508 executable weeks in original order. Whitelist inputs before any ranking."""
    reference = _reference()
    original = archive.check_scores()
    guard(
        original.industry_date.lt(original.signal).all()
        and original["sample"].drop_duplicates().tolist()
        == ["dev", "recent", "snapshot"]
        and original.signal.is_monotonic_increasing,
        "样本或行业时点不符",
    )
    z = original.loc[original["sample"].isin(["dev", "recent"]), OBSERVED].copy()
    del original
    parts = []
    for tag, count in (("dev", 408), ("recent", 100)):
        recent = tag == "recent"
        m = Market("all") if recent else market()
        times = (
            [t for t in weekly_indices(m.days) if m.days[t + 1] >= "2025-01-01"]
            if recent
            else score_times(m)
        )
        guard(len(times) == count, "历史可执行周数不符")
        rebuilt = _rebuild(m, z.loc[z["sample"].eq(tag)], times)
        if not recent:
            fields = [*FIELDS, "defensive", "leader"]
            old = pd.read_parquet(reference, columns=[*FIELDS, "base", "leader"])
            old = old.rename(columns={"base": "defensive"})
            pd.testing.assert_frame_equal(
                rebuilt[fields].reset_index(drop=True),
                old,
                check_exact=True,
                check_dtype=False,
            )
        parts.append(rebuilt)
        del m
    out = pd.concat(parts)
    guard(
        out.columns.tolist() == COLUMNS and out.index.equals(z.index),
        "历史评分顺序变化",
    )
    return out.reset_index(drop=True)


def snapshot():
    """Re-score only the pinned, committed daily capture. Never prepare or install a plan."""
    saved = _plan()
    bars, members, meta = daily.read(DAY)
    days, index, stocks = scores._validate(DAY, bars, members, meta)
    m = scores._context(days, index, stocks, members, meta["industry_day"])
    frame, data = scores._features(m, members.set_index("code").name)
    scores._predict(scores._models(DAY), frame, data)
    names = ["code", "industry", "price", "combined", "defensive"]
    old = pd.DataFrame(saved["stocks"].values()).sort_values("code", ignore_index=True)
    pd.testing.assert_frame_equal(frame[names], old[names], check_exact=True)
    t = len(m.days) - 1
    x = frame.assign(t=t, j=frame.code.map(m.panel.j), sample="snapshot", execute="")
    out = _rebuild(m, x[OBSERVED], [t], snapshot=True)
    detail = saved["details"]
    guard(
        out.defensive.equals(frame.defensive)
        and out.state.eq(detail["regime"]).all()
        and all(out[k].eq(detail[k]).all() for k in METRICS),
        "封存行情或防守分数不符",
    )
    return out
