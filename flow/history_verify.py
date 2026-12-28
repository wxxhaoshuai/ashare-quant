"""Independent numpy/pandas and scalar checks for the exchange-funded follow-up."""

from math import isclose

import numpy as np
import pandas as pd

from flow import OUT
from flow.funding import FACTORS, funding_fit
from flow.history import DEST, review_history
from flow.history_source import read
from flow.overlay import MODELS
from flow.pnl import attribute
from growth.design import load
from ingest import sha
from reconcile import checked


def _direction(parts, all_positive, all_negative):
    if sum(s > 0 for s in parts) >= 3 and parts[-1] > 0 and all_positive:
        return 1
    if sum(s < 0 for s in parts) >= 3 and parts[-1] < 0 and all_negative:
        return -1
    return 0


def _bisect(buy, cash, days, alerts=()):
    """Return categorical results using explicit week/ticker loops and median ranks."""
    eligible = (
        buy.notna().all(axis=0) & (cash > 0).all(axis=0) & cash.notna().all(axis=0)
    )
    y = buy.loc[:, eligible]
    x = cash.loc[:, eligible]
    ratios = []
    valid = []
    for k in range(4):
        kept = [d for d in days[5 * k : 5 * (k + 1)] if d not in alerts]
        if len(kept) < 3:
            return pd.Series(2, index=buy.columns), None, None
        valid.extend(kept)
        ratios.append(y.loc[kept].sum() / x.loc[kept].sum())
    all_ratio = y.loc[valid].sum() / x.loc[valid].sum()
    weekly_median = float(all_ratio.median())
    z = pd.concat(ratios, axis=1)
    relative = z - z.median()
    result = pd.Series(2, index=buy.columns)
    result.loc[eligible] = [
        _direction(v, a > weekly_median, a < weekly_median)
        for v, a in zip(relative.to_numpy(), all_ratio, strict=True)
    ]
    return result, all_ratio, (relative > 0).sum(axis=1)


def raw_match(m, z, source, meta):
    """Check every 20-session observation, including exclusions and the extra one-day lag."""
    ds = m.days
    data = source[source.code.isin(z.code.unique())]
    dayset = set(meta["days"])
    observed = data.pivot(index="date", columns="code", values="buy")
    stock_codes = z.code.unique().tolist()
    cash = pd.DataFrame(
        m.panel.amount[:, [m.panel.j[s] for s in stock_codes]],
        index=ds,
        columns=stock_codes,
    )
    margin = data.pivot(index="date", columns="code", values="balance")
    repay = data.pivot(index="date", columns="code", values="repay").astype(float)
    for t, g in z.groupby("t", sort=True):
        lookup = g.set_index("code")
        names = lookup.index
        dates = ds[t - 20 : t]
        time = ds[t]
        checked(
            g.credit_first.eq(dates[0]).all()
            and g.credit_last.eq(ds[t - 1]).all()
            and g.signal.eq(time).all(),
            "错用融资日期 " + time,
        )
        rows = observed.reindex(index=dates, columns=names)
        trades = cash.loc[dates, names]
        actual, ratios, high = _bisect(rows, trades, dates)
        np.testing.assert_array_equal(actual, lookup.financing)
        np.testing.assert_array_equal(high.reindex(names), lookup.high_blocks)
        np.testing.assert_allclose(
            ratios.reindex(names), lookup.buy_share, atol=1e-12, rtol=0
        )
        checked(
            isclose(lookup.credit_median.iloc[0], ratios.median(), abs_tol=1e-12),
            "融资占比的中位数不同",
        )
        s = (
            rows.tail(5).sum() / trades.tail(5).sum()
            - rows.head(15).sum() / trades.head(15).sum()
        )
        np.testing.assert_allclose(
            s.where(actual.ne(2)), lookup.share_shift, atol=1e-12, rtol=0
        )
        sites = meta["summary"]["balance_alert_days"]
        trimmed, *_ = _bisect(rows, trades, dates, sites)
        np.testing.assert_array_equal(trimmed, lookup.sensitivity)
        prior = ds[t - 21 : t - 1]
        if ds[t - 22] in dayset:
            lagged, *_ = _bisect(
                observed.reindex(index=prior, columns=names),
                cash.loc[prior, names],
                prior,
            )
            np.testing.assert_array_equal(lagged, lookup.previous_financing)
        else:
            checked(lookup.previous_financing.eq(2).all(), "缺失滞后观察被补齐")
        # The exact observed balances are compared separately from buy amounts.
        bal = margin.reindex(index=ds[t - 21 : t], columns=names)
        residual = (
            bal.diff().iloc[1:] - rows + repay.reindex(index=dates, columns=names)
        )
        alerts = (residual.abs() > meta["detail_alert_yuan"]).any()
        np.testing.assert_array_equal(alerts, lookup.balance_alert)
        change = bal.iloc[-1] - bal.iloc[0]
        states = bal.iloc[::5].diff().drop(index=bal.index[0]).T
        ok = (
            ~alerts
            & bal.notna().all(axis=0)
            & (~names.str.startswith("sh.") | residual.notna().all(axis=0))
        )
        balance = [
            _direction(delta, d > 0, d < 0) if v else 2
            for delta, d, v in zip(states.to_numpy(), change, ok, strict=True)
        ]
        np.testing.assert_array_equal(balance, lookup.balance_state)


def verify_correction(z, labels, logs, days):
    """Fit a weighted, augmented least-squares system independent of the normal equations."""
    target = labels.groupby(z.t).rank(pct=True) - 0.5 - z.combined
    ok = z.financing.ne(2)
    values = z[FACTORS].where(ok, axis=0)
    ranks = values.groupby(z.t).rank()
    n = values.groupby(z.t).transform("count")
    X = ((ranks - (n + 1) * 0.5) / n).fillna(0)
    observed = ok & target.notna()
    all_dates = z.t.unique()
    for i, r in enumerate(logs):
        t = all_dates[i * 4]
        checked(r["cut"] == t and r["day"] == days[t], "融资权重或引用日期错位")
        training = (z.t + 21 <= t) & observed
        nweek = z.loc[training, "t"].nunique()
        checked(
            nweek == r["training_weeks"] and r["active"] == (nweek >= 52),
            "融资拟合周数或门槛错误",
        )
        if r["active"]:
            checked(
                r["last_target"] == int(z.loc[training, "t"].max() + 21) <= t,
                "融资训练越界",
            )
            cnt = z.t[training].value_counts()
            scale = np.sqrt(nweek * z.t[training].map(cnt)).to_numpy()
            A = np.vstack(
                [X[training].to_numpy() / scale[:, None], np.eye(3) / np.sqrt(12)]
            )
            b = np.r_[target[training].to_numpy() / scale, np.zeros(3)]
            fitted = np.linalg.lstsq(A, b, rcond=None)[0]
        else:
            fitted = np.zeros(3)
        np.testing.assert_allclose(r["weights"], fitted, rtol=0, atol=1e-12)
        batch = z.t.isin(all_dates[i * 4 : i * 4 + 4])
        np.testing.assert_allclose(
            z.funded[batch],
            z.combined[batch] + X[batch].to_numpy() @ fitted,
            rtol=0,
            atol=1e-12,
        )
        if i in (0, len(logs) - 1) or (r["active"] and not logs[i - 1]["active"]):
            prior = z[z.t <= t].copy()
            alt = labels.loc[prior.index].where(prior.t + 21 <= t)
            output, _ = funding_fit(prior, alt)
            pd.testing.assert_frame_equal(
                output, prior[output.columns], check_exact=True
            )


def verify(historical):
    from features import Market

    raw, meta = read()
    h = review_history()
    receipt = load(OUT / "exchange_reproduction.json")
    checked(
        receipt["parent"] == sha(DEST / "complete.json")
        and receipt["bytestable"]
        and receipt["accounts"] == 21,
        "缺少一致的融资重建凭证",
    )
    z = h["predictions"]
    base = historical[historical["sample"].isin(["recent", "snapshot"])].reset_index(
        drop=True
    )
    cols = [
        "signal",
        "execute",
        "industry",
        "code",
        "t",
        "j",
        "label",
        "price",
        "combined",
        "score",
    ]
    pd.testing.assert_frame_equal(z[cols], base[cols], check_exact=True)
    m = Market("all")
    raw_match(m, z, raw, meta)
    verify_correction(z, base.gain, h["coefficients"], m.days)
    # A separate path to the two primary paired comparisons.
    w = z[z["sample"] == "recent"].copy()
    w["y"] = base.gain.loc[w.index]
    gross = h["weekly"].set_index("signal")

    def cross(selection):
        return w.loc[selection].groupby("signal").y.mean().reindex(gross.index)

    for field, mask in (
        ("financing", w.financing.ne(2)),
        ("alignment", w.financing.ne(2) & w.label.eq(1)),
    ):
        gain = cross(mask & w.financing.eq(1)) - cross(mask)
        np.testing.assert_allclose(
            gain, gross[field + "_spread"], atol=1e-12, rtol=0, equal_nan=True
        )
        summary = h["effects"]["effects"][field]
        checked(
            int(gain.count()) == summary["n"]
            and int(gain.gt(0).sum()) == summary["positive"]
            and isclose(float(gain.mean()), summary["avg"], abs_tol=1e-12),
            "逐周融资分组统计错误",
        )
    for row in h["accounts"]:
        k, pool, mode = row["model"], row["pool"], row["mode"]
        checked(
            k in MODELS
            and row["orders"] == row["fills"] + sum(row["reasons"].values()),
            "拒单统计不全",
        )
        place = DEST / "ledgers" / k / pool / mode
        pnl = attribute(place)
        checked(
            all(
                row[k] == pnl[k]
                for k in (
                    "top",
                    "bottom",
                    "price_fen",
                    "net_fen",
                    "cost_fen",
                    "dividend_fen",
                    "end_fen",
                )
            ),
            "交易所试验损益不一致",
        )
    print(
        "融资扩展通过",
        len(raw),
        "条原始观察",
        len(z),
        "条个股评分",
        len(h["accounts"]),
        "本账户",
        flush=True,
    )
