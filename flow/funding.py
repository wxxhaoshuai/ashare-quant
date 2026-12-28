"""Historical exchange observations and a small, dated correction to the fixed combined model."""

import numpy as np
import pandas as pd

from flow import HERE, OUT
from flow.credit import measure
from flow.features import IDS
from flow.history_fetch import REG
from growth.design import load
from ingest import sha
from reconcile import checked

REGISTER = OUT / "funding_plan.json"
FACTORS = ["buy_share", "share_shift", "high_blocks"]
DAYS = 20
OBSERVED = [*IDS, "sample", "label", "price", "combined", "score"]


def config():
    cfg = load(HERE / "funding_plan.json")
    checked(
        load(REGISTER) == {"plan": cfg, "parent": sha(REG)}
        and cfg["base"] == "combined"
        and cfg["hold"] == 20
        and cfg["refit"] == 4
        and cfg["min_weeks"] == 52,
        "融资修正方案登记不一致",
    )
    return cfg


def window(panel, day, codes, raw, audit):
    """Use 21 dated balances and the last 20 buy and turnover fields. No label argument."""
    t = panel.t[day]
    dates = panel.days[t - 21 : t]
    checked(len(dates) == 21 and dates[-1] < day, "融资窗口不足或跨越信号")
    data = raw[raw.date.isin(dates) & raw.code.isin(codes)].copy()
    # Validate dates separately from ticker coverage. A missing security is not zero.
    checked(
        max(data.date) < day and len(set(codes)) == len(codes) and len(codes) >= 2,
        "信号日融资资料不可用",
    )
    alerts = [d for d in dates[1:] if d in audit["summary"]["balance_alert_days"]]
    ok = (
        np.asarray([d not in alerts for d in dates[1:]]).reshape(4, 5).sum(axis=1).min()
        >= 3
    )
    local = {
        "summary": {"balance_alert_days": alerts if ok else []},
        "detail_alert_yuan": audit["detail_alert_yuan"],
    }
    obs, scope, details = measure(panel, day, codes, data, local)
    if not ok:
        # Invalid diagnostic sub-period. Preserve its primary observation unchanged.
        obs["sensitivity"] = 2
    valid = obs.financing.ne(2).to_numpy()
    flows = details.buy.to_numpy(dtype=float, na_value=np.nan).reshape(len(codes), 21)[
        :, 1:
    ]
    amounts = details.turnover.to_numpy(dtype=float, na_value=np.nan).reshape(
        len(codes), 21
    )[:, 1:]
    missing = np.sum(~np.isfinite(flows), axis=1)
    suspended = np.sum(~np.isfinite(amounts) | (amounts <= 0), axis=1)
    np.testing.assert_array_equal(valid, (missing == 0) & (suspended == 0))
    numerator = flows[:, :15].sum(axis=1)
    denominator = amounts[:, :15].sum(axis=1)
    prior = np.divide(
        numerator, denominator, out=np.full(len(codes), np.nan), where=valid
    )
    obs["share_shift"] = obs.share4 - prior
    obs["missing_fin_days"] = missing
    obs["missing_price_days"] = suspended
    obs["credit_first"] = dates[1]
    obs["credit_last"] = dates[-1]
    obs["alert_days"] = len(alerts)
    obs["credit_median"] = scope["median"]
    checked(
        obs[FACTORS].notna().all(axis=1).eq(valid).all()
        and obs.loc[~valid, FACTORS].isna().all().all()
        and obs.loc[valid, "buy_share"].between(0, 1).all()
        and obs.loc[valid, "high_blocks"].between(0, 4).all(),
        "融资字段缺失状态异常",
    )
    return obs


def observations(panel, scores, values, audit):
    """Compute immutable predictors before attaching labels or measuring performance."""
    required = (
        scores.loc[scores["sample"].isin(["recent", "snapshot"]), OBSERVED]
        .copy()
        .reset_index(drop=True)
    )
    checked(
        required.t.is_monotonic_increasing
        and not required.duplicated(["signal", "code"]).any(),
        "评分周或代码错位",
    )
    listed = values[values.code.isin(required.code.unique())].copy()
    dates = set(listed.date.unique())
    available = set(audit["days"])
    checked(dates <= available, "明细中存在未核验的交易日")
    pieces = []
    for t, g in required.groupby("t", sort=False):
        signal = panel.days[t]
        codes = g.code.tolist()
        observed = panel.days[t - 21 : t]
        checked(
            g.signal.eq(signal).all()
            and set(observed) <= available
            and set(observed) <= dates,
            "信号期原件不齐 " + signal,
        )
        recent = window(panel, signal, codes, listed, audit)
        checked(recent.code.tolist() == codes, "融资与评分证券错位")
        prior_dates = panel.days[t - 22 : t - 1]
        if (
            len(prior_dates) == 21
            and set(prior_dates) <= available
            and set(prior_dates) <= dates
        ):
            lag = window(panel, panel.days[t - 1], codes, listed, audit)
            recent["previous_financing"] = lag.financing
            recent["previous_credit_last"] = lag.credit_last
        else:
            recent["previous_financing"] = 2
            recent["previous_credit_last"] = ""
        recent.index = g.index
        pieces.append(recent.drop(columns="code"))
    joined = pd.concat([required, pd.concat(pieces)], axis=1)
    joined["aligned"] = joined.financing.eq(1) & joined.label.eq(1)
    joined["confirmed_ratio"] = joined.aligned & joined.sensitivity.eq(1)
    checked(
        joined.columns.is_unique
        and joined.credit_last.lt(joined.signal).all()
        and joined.previous_credit_last.lt(joined.credit_last).all()
        and "gain" not in joined
        and np.isfinite(joined[["price", "combined", "score"]]).all().all(),
        "资金观察含未来信息或无效值",
    )
    return joined


def basis(z):
    """Only issuer-relative, directly disclosed financing inputs. No balances in the correction."""
    observed = z.financing.ne(2)
    checked(
        z.financing.isin([-1, 0, 1, 2]).all()
        and z.loc[observed, FACTORS].notna().all().all()
        and z.loc[~observed, FACTORS].isna().all().all(),
        "融资缺失股票不能补值训练",
    )
    sub = z.groupby("t", sort=False)[FACTORS]
    n = sub.transform("count")
    x = (sub.rank() - (n + 1) / 2) / n.replace(0, np.nan)
    mat = x.fillna(0.0).to_numpy()
    checked(
        np.isfinite(mat).all()
        and (np.abs(mat) <= 0.5).all()
        and (mat[~observed] == 0).all(),
        "校正矩阵有误",
    )
    return mat


def funding_fit(obs, gain):
    """Learn only from fully matured target weeks. Early and missing predictions remain unchanged."""
    cfg = config()
    checked(
        obs.index.equals(pd.RangeIndex(len(obs)))
        and obs.index.equals(gain.index)
        and obs.t.is_monotonic_increasing
        and not obs.duplicated(["signal", "code"]).any()
        and obs.credit_last.lt(obs.signal).all(),
        "资金修正样本次序异常",
    )
    g = obs.groupby("t", sort=True).indices
    times = sorted(g)
    mat = basis(obs)
    base = obs.combined.to_numpy()
    ranks = gain.groupby(obs.t).rank(pct=True)
    y = (ranks - 0.5).to_numpy() - base
    valid = np.isfinite(y) & obs.financing.ne(2).to_numpy()
    log = []
    output = obs[["signal", "code", "t", "combined"]].copy()
    output["delta_share"] = 0.0
    output["delta_shift"] = 0.0
    output["delta_blocks"] = 0.0
    output["active"] = False
    output["fit_day"] = ""
    components = ["delta_share", "delta_shift", "delta_blocks"]
    for i in range(0, len(times), cfg["refit"]):
        cut = times[i]
        test = times[i : i + cfg["refit"]]
        idx = np.concatenate([g[t] for t in test])
        train = [t for t in times if t + 21 <= cut and valid[g[t]].any()][-208:]
        active = len(train) >= cfg["min_weeks"]
        w = np.zeros(3)
        count = 0
        if active:
            gram = np.zeros((3, 3))
            cross = np.zeros(3)
            for t in train:
                block = g[t]
                used = block[valid[block]]
                a = mat[used]
                gram += a.T @ a / len(used)
                cross += a.T @ y[used] / len(used)
                count += len(used)
            w = np.linalg.solve(gram / len(train) + np.eye(3) / 12, cross / len(train))
        day = obs.iloc[idx[0]].signal
        log.append(
            {
                "cut": int(cut),
                "day": day,
                "active": active,
                "first": int(train[0]) if train else None,
                "last_target": int(train[-1] + 21) if train else None,
                "training_weeks": len(train),
                "training_rows": count,
                "weights": w.tolist(),
            }
        )
        output.loc[idx, components] = mat[idx] * w
        output.loc[idx, "active"] = active
        output.loc[idx, "fit_day"] = day
    output["funded"] = output.combined + output[components].sum(axis=1)
    output["funded_score"] = (
        (output.groupby("t").funded.rank() - 1)
        / (output.groupby("t").funded.transform("size") - 1)
        * 100
    )
    untouched = ~output.active | obs.financing.eq(2)
    checked(
        all(v["last_target"] is None or v["last_target"] <= v["cut"] for v in log)
        and (output.funded[untouched] == output.combined[untouched]).all()
        and output.fit_day.le(output.signal).all()
        and output.funded_score.between(0, 100).all()
        and np.isfinite(output.funded).all(),
        "融资校正输出无效或越界",
    )
    return output.drop(columns=["signal", "code", "t", "combined"]), log
