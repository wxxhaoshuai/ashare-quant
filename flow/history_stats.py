"""Estimate weekly differences on the same dated stocks. Never select on a realized return."""

import numpy as np
import pandas as pd

from flow.analysis import interval
from reconcile import checked

TESTS = {
    "alignment": "量价偏强且融资偏高，减去量价偏强组",
    "financing": "融资买入占比偏高，减去融资可比池",
    "aligned_pool": "两项同时偏强，减去融资可比池",
    "clean_alignment": "剔除异常日后，两项偏强减去量价偏强组",
    "clean_financing": "剔除异常日后，融资偏高减去可比池",
    "delay_alignment": "再滞后一天，两项偏强减去量价偏强组",
    "delay_financing": "再滞后一天，融资偏高减去可比池",
    "industry_financing": "融资偏高减去其他有可比记录的同行",
}
SIGNALS = {
    "buy_share": "融资买入占成交额的比例",
    "share_shift": "最后五日买入占比与前十五日的差",
    "high_blocks": "四段中高于同期中位数的段数",
}
KEYS = ["signal", "code"]


def _summary(series):
    data = pd.Series(series, dtype=float)
    checked(not np.isinf(data).any(), "周收益无穷大")
    if data.count() >= 13:
        return interval(data.to_numpy())
    return {
        "avg": float(data.mean()) if data.count() else None,
        "n": int(data.count()),
        "positive": int(data.gt(0).sum()),
        "range": [None, None],
    }


def _industry(group, valid, high):
    # A stock is paired with the available *other* companies in the same industry and week.
    money = group.gain.where(valid)
    sectors = money.groupby(group.industry)
    n = sectors.transform("count") - 1
    others = (sectors.transform("sum") - money) / n.where(n > 0)
    matched = high & money.notna() & others.notna()
    return (
        money[matched].mean(),
        others[matched].mean(),
        int(matched.sum()),
        int(valid.sum()),
    )


def _pair(group, main, comparison):
    possible = main & group.gain.notna()
    target = comparison & group.gain.notna()
    return (
        group.gain[possible].mean(),
        group.gain[target].mean(),
        int(possible.sum()),
        int(target.sum()),
    )


def _ic(frame, field):
    x = frame[[field, "gain"]].dropna()
    if len(x) < 3 or x[field].nunique() <= 1 or x.gain.nunique() <= 1:
        return np.nan
    ranked = x.rank()
    return ranked[field].corr(ranked.gain)


def weekly_results(frame):
    checked(
        frame["sample"].eq("recent").all()
        and frame.signal.is_monotonic_increasing
        and not frame.duplicated(KEYS).any()
        and frame.credit_last.lt(frame.signal).all(),
        "融资对照周表越界",
    )
    stats = []
    for signal, g in frame.groupby("signal", sort=False):
        strong = g.label.eq(1)
        high = g.financing.eq(1)
        valid = g.financing.ne(2)
        active = bool(g.active.iloc[0])
        measured = g.gain.notna()
        checked(
            g.active.nunique() == 1
            and g.execute.nunique() == 1
            and g.credit_last.nunique() == 1
            and g.credit_median.nunique() == 1
            and g.alert_days.nunique() == 1
            and g.t.nunique() == 1
            and g.code.is_unique,
            "同周数据版本不符",
        )
        row = {
            "signal": signal,
            "execute": g.execute.iloc[0],
            "credit_last": g.credit_last.iloc[0],
            "available": len(g),
            "complete": int(valid.sum()),
            "high": int(high.sum()),
            "strong": int(strong.sum()),
            "observed_strong": int((strong & valid).sum()),
            "both": int((strong & high).sum()),
            "robust_both": int(g.confirmed_ratio.sum()),
            "alert_days": int(g.alert_days.iloc[0]),
            "balance_blocked": int(g.balance_alert.sum()),
            "credit_median": float(g.credit_median.iloc[0]),
            "mature": int(measured.sum()),
            "valid_return": int((valid & measured).sum()),
            "active": active,
        }
        comparisons = {}
        for field, prefix in (
            ("financing", ""),
            ("sensitivity", "clean_"),
            ("previous_financing", "delay_"),
        ):
            pos = g[field].eq(1)
            ok = g[field].ne(2)
            comparisons[prefix + "alignment"] = _pair(g, pos & strong, ok & strong)
            comparisons[prefix + "financing"] = _pair(g, pos, ok)
        comparisons["aligned_pool"] = _pair(g, high & strong, valid)
        comparisons["industry_financing"] = _industry(g, valid, high)
        checked(set(comparisons) == set(TESTS), "漏列融资对照")
        for k in TESTS:
            group, base, n, control_n = comparisons[k]
            row[k + "_target"] = group
            row[k + "_control"] = base
            row[k + "_count"] = n
            row[k + "_control_count"] = control_n
            row[k + "_spread"] = group - base
        for name in (*SIGNALS, "combined", "funded"):
            row[name + "_ic"] = _ic(g, name)
        row["ic_delta"] = row["funded_ic"] - row["combined_ic"] if active else np.nan
        stats.append(row)
    return pd.DataFrame(stats)


def describe(observations, gain):
    checked(
        "gain" not in observations
        and observations.index.equals(gain.index)
        and gain[observations["sample"] == "snapshot"].isna().all()
        and np.isfinite(gain[gain.notna()]).all(),
        "收益错位或末周存在标签",
    )
    full = observations.loc[observations["sample"] == "recent"].copy()
    full["gain"] = gain.loc[full.index]
    weekly = weekly_results(full)
    completed = weekly[weekly.mature.gt(0)]
    checked(
        not completed.empty
        and completed.signal.max() < weekly.signal.max()
        and (completed["available"] >= completed.complete).all()
        and (completed.complete >= completed.high).all()
        and (completed.high >= completed.both).all(),
        "融资分组样本异常",
    )
    effects = {}
    for k, title in TESTS.items():
        diff = completed[k + "_spread"]
        paired = completed[diff.notna()]
        checked(len(paired) > 0, "没有可比周 " + k)
        desc = _summary(diff)
        desc.update(
            {
                "name": title,
                "group": float(paired[k + "_target"].mean()),
                "base": float(paired[k + "_control"].mean()),
                "rows": int(paired[k + "_count"].sum()),
                "annual": {
                    year: _summary(s[k + "_spread"])
                    for year, s in completed.groupby(completed.execute.str[:4])
                },
            }
        )
        np.testing.assert_allclose(
            desc["group"] - desc["base"], desc["avg"], atol=1e-12, rtol=0
        )
        effects[k] = desc
    rank = {k: _summary(completed[k + "_ic"]) for k in SIGNALS}
    matched = completed[completed.active]
    # Active period comparisons are carried out after the first correction fit.
    changes = {}
    for k in ("combined_ic", "funded_ic", "ic_delta"):
        changes[k] = _summary(matched[k])
    coverage = {
        k: int(weekly[k].sum())
        for k in [
            "available",
            "complete",
            "high",
            "strong",
            "observed_strong",
            "both",
            "robust_both",
            "balance_blocked",
            "mature",
            "valid_return",
        ]
    }
    unavailable = full.financing.eq(2)
    missing = full.missing_fin_days.gt(0)
    no_turn = full.missing_price_days.gt(0)
    checked(unavailable.eq(missing | no_turn).all(), "缺数统计有误")
    active = weekly[weekly.active]
    checked(not active.empty and len(matched) > 0, "校正期内没有成熟标签")
    coverage.update(
        {
            "weeks": len(weekly),
            "valid_weeks": len(completed),
            "first": weekly.signal.iloc[0],
            "last": weekly.signal.iloc[-1],
            "last_mature": completed.signal.iloc[-1],
            "missing_report_only": int((missing & ~no_turn).sum()),
            "missing_value_only": int((no_turn & ~missing).sum()),
            "both_missing": int((missing & no_turn).sum()),
            "complete_min": int(weekly.complete.min()),
            "high_min": int(weekly.high.min()),
            "active_weeks": len(active),
            "mature_active": len(matched),
            "first_active": active.signal.iloc[0],
            "active_execute": active.execute.iloc[0],
        }
    )
    return {
        "coverage": coverage,
        "effects": effects,
        "rank": rank,
        "change": changes,
    }, weekly
