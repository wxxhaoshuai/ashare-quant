"""Descriptive exchange margin overlay. No estimate of unobservable counterparty trades."""

import numpy as np
import pandas as pd

from flow.margin import load_margin
from flow.pressure import classify
from reconcile import checked


def shares(buy, amount, include):
    # Exclude the same questionable dates in both markets for the sensitivity view.
    def parts(values):
        return (
            np.where(include[None, :], values, 0.0)
            .reshape(len(values), 4, 5)
            .sum(axis=2)
        )

    cash, volume = parts(buy), parts(amount)
    valid = (
        np.isfinite(cash).all(axis=1)
        & np.isfinite(volume).all(axis=1)
        & (volume > 0).all(axis=1)
    )
    checked(valid.sum() >= 2, "可比较融资标的不足")
    ratio = np.divide(cash, volume, out=np.full_like(cash, np.nan), where=volume > 0)
    aggregate = np.divide(
        cash.sum(axis=1),
        volume.sum(axis=1),
        out=np.full(len(cash), np.nan),
        where=valid,
    )
    middle = np.median(ratio[valid], axis=0)
    med = float(np.median(aggregate[valid]))
    blocks = np.sign(ratio - middle)
    signal = classify(blocks, aggregate > med, aggregate < med, valid)
    return ratio, aggregate, middle, med, signal


def measure(p, day, codes, values, audit):
    checked(len(set(codes)) == len(codes) and p.t[day] >= 21, "融资观察窗口不足")
    dates = p.days[p.t[day] - 21 : p.t[day]]
    window = dates[1:]
    index = pd.MultiIndex.from_product([codes, dates], names=["code", "date"])
    selected = values[values.code.isin(codes) & values.date.isin(dates)]
    checked(
        not selected.duplicated(["code", "date"]).any(),
        "融资观察期内同一证券出现重复日期",
    )
    obs = selected.set_index(["code", "date"]).reindex(index)

    def wide(col):
        return obs[col].to_numpy(dtype=float, na_value=np.nan).reshape(len(codes), 21)

    bal = wide("balance")
    buy = wide("buy")[:, 1:]
    repay = wide("repay")[:, 1:]
    codes_at = np.asarray([p.j[c] for c in codes])
    amounts = p.amount[p.t[day] - 20 : p.t[day], codes_at].T
    checked((np.isnan(bal) | (np.isfinite(bal) & (bal >= 0))).all(), "融资余额无效")
    valid_amount = np.isfinite(amounts) & (amounts > 0)
    checked(
        (
            np.isnan(buy)
            | ((buy >= 0) & np.isfinite(buy) & (~valid_amount | (buy <= amounts + 0.5)))
        ).all(),
        "融资买入额无效或超过成交额",
    )
    valid_buy = np.isfinite(buy).all(axis=1) & valid_amount.all(axis=1)
    usable = np.where(valid_buy[:, None], buy, np.nan)
    alerts = [d for d in window if d in audit["summary"]["balance_alert_days"]]
    normal = np.asarray([d not in alerts for d in window])
    checked(normal.reshape(4, 5).sum(axis=1).min() >= 3, "每段过多差异日，无法稳健复核")
    ratio, aggregate, medians, median, activity = shares(
        usable, amounts, np.ones(20, dtype=bool)
    )
    *_, sensitivity = shares(usable, amounts, normal)
    delta = np.diff(bal[:, ::5], axis=1)
    net = bal[:, -1] - bal[:, 0]
    residual = np.diff(bal, axis=1) - buy + repay
    sh = np.array([c.startswith("sh.") for c in codes])
    complete = np.isfinite(bal).all(axis=1) & (~sh | np.isfinite(residual).all(axis=1))
    # A large discrepancy on any day for this stock blocks balance inference.
    # Shenzhen does not supply a repayment field. Its balance is observed only.
    alert = (
        np.isfinite(residual) & (np.abs(residual) > audit["detail_alert_yuan"])
    ).any(axis=1) & sh
    balance = classify(np.sign(delta), net > 0, net < 0, complete & ~alert)
    out = pd.DataFrame(
        {
            "code": codes,
            "margin_buy": usable.sum(axis=1),
            "margin_value": np.where(valid_buy, amounts.sum(axis=1), np.nan),
            "buy_share": aggregate,
            "financing": activity,
            "sensitivity": sensitivity,
            "high_blocks": np.where(valid_buy, (ratio > medians).sum(axis=1), np.nan),
            "balance_last": bal[:, -1],
            "balance_delta": np.where(complete & ~alert, net, np.nan),
            "balance_alert": alert,
            "balance_state": balance,
            "balance_checked": complete & sh & ~alert,
        }
    )
    for i in range(4):
        out[f"share{i + 1}"] = ratio[:, i]
    summary = {
        "signal": day,
        "first": window[0],
        "last": window[-1],
        "blocks": [[window[i], window[i + 4]] for i in range(0, 20, 5)],
        "median": median,
        "medians": medians.tolist(),
        "matched": int(valid_buy.sum()),
        "affected": int(alert.sum()),
        "alerts": alerts,
        "count": len(codes),
        "signal_day_ignored": True,
    }
    daily = obs.reset_index()
    daily["turnover"] = p.amount[
        daily.date.map(p.t).to_numpy(), daily.code.map(p.j).to_numpy()
    ]
    daily["residual"] = daily.groupby("code").balance.diff() - daily.buy + daily.repay
    return out, summary, daily


def credit(m, snapshot):
    data, audit = load_margin()
    day = snapshot.signal.iloc[0]
    checked(
        snapshot.signal.nunique() == 1 and snapshot["sample"].eq("snapshot").all(),
        "仅作末周旁路观察",
    )
    return measure(m.panel, day, snapshot.code.tolist(), data, audit)
