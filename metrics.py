"""Out-of-sample daily accounting metrics, with an explicit initial NAV and continuous holdings."""

import numpy as np
import pandas as pd

from reconcile import checked


def ratio(a, b):
    return float(a / b) if b and np.isfinite(a / b) else None


def annual_stats(ret, bench, dates, prior):
    ret = np.asarray(ret, float)
    bench = np.asarray(bench, float)
    checked(
        len(ret) == len(bench) == len(dates)
        and len(ret) > 1
        and np.isfinite(ret).all()
        and np.isfinite(bench).all()
        and np.min(ret) > -1,
        "invalid daily return series",
    )
    years = (pd.Timestamp(dates[-1]) - pd.Timestamp(prior)).days / 365.2425
    checked(years > 0, "non-positive observation time")
    nav = np.r_[1.0, np.cumprod(1 + ret)]
    base = np.r_[1.0, np.cumprod(1 + bench)]
    dd = nav / np.maximum.accumulate(nav) - 1
    trough = int(np.argmin(dd))
    peak = int(np.argmax(nav[: trough + 1]))
    labels = [prior, *dates]
    recovered = np.flatnonzero(nav[trough:] >= nav[peak])
    diff = ret - bench
    cagr = float(nav[-1] ** (1 / years) - 1)
    benchmark_cagr = float(base[-1] ** (1 / years) - 1)
    return dict(
        total=float(nav[-1] - 1),
        cagr=cagr,
        annual_excess=cagr - benchmark_cagr,
        benchmark_total=float(base[-1] - 1),
        benchmark_cagr=benchmark_cagr,
        total_excess=float(nav[-1] - base[-1]),
        volatility=float(ret.std(ddof=1) * np.sqrt(242)),
        sharpe=ratio(ret.mean() * np.sqrt(242), ret.std(ddof=1)),
        information=ratio(diff.mean() * np.sqrt(242), diff.std(ddof=1)),
        drawdown=float(-dd[trough]),
        peak=labels[peak],
        trough=labels[trough],
        recovery=labels[trough + int(recovered[0])] if len(recovered) else None,
        first=dates[0],
        last=dates[-1],
        days=len(ret),
        years=years,
    )


def block_interval(ret, benchmark, dates, block=8, draws=2000):
    """Paired circular moving blocks of weekly log returns, annualized relative return."""
    series = pd.Series(np.log1p(ret) - np.log1p(benchmark), index=pd.DatetimeIndex(dates))
    values = series.groupby(series.index.to_period("W-FRI")).sum().to_numpy()
    n = len(values)
    rng = np.random.default_rng(20261214)
    starts = rng.integers(n, size=(draws, (n + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)) % n
    samples = values[indices.reshape(draws, -1)[:, :n]]
    annual = np.expm1(samples.mean(axis=1) * 52)
    return np.quantile(annual, [0.025, 0.975]).tolist()


def information_coefficients(scores, labels, days):
    frame = scores.merge(
        labels[["t", "j", "available", "label"]], on=["t", "j"], how="left", validate="one_to_one"
    )
    frame = frame[np.isfinite(frame.label)].copy()
    frame["mature"] = np.asarray(days)[frame.available.values]
    rows = []
    for dt, group in frame.groupby("execute"):
        values = group[["momentum", "alpha", "defensive", "label"]].rank(method="average")
        row = {"date": dt, "mature": group.mature.iloc[0], "obs": len(group)}
        row.update(values.corr()["label"].drop("label").to_dict())
        rows.append(row)
    return pd.DataFrame(rows)


def review_ic(ic, name, start, end):
    if name == "equal":
        return {}
    col = "alpha" if name == "buffered" else name
    relevant = ic.loc[ic.date.ge(start) & ic.mature.le(end), col].dropna()
    if len(relevant) < 2:
        return {"ic_weeks": len(relevant), "ic": None, "icir": None}
    return {
        "ic_weeks": len(relevant),
        "ic": float(relevant.mean()),
        "icir": ratio(relevant.mean(), relevant.std(ddof=1)),
    }


def benchmark_metrics(index, periods, reference):
    out = {}
    for code in ["H00300", "H00984", "000300"]:
        out[code] = {}
        for tag, (a, b) in periods.items():
            window = index.loc[a:b]
            prior = index.index[index.index.get_loc(window.index[0]) - 1]
            out[code][tag] = annual_stats(
                index[code].pct_change().loc[a:b],
                index[reference].pct_change().loc[a:b],
                window.index.tolist(),
                prior,
            )
    return out


def account_metrics(path, cfg, index, periods, ic):
    def table(tag):
        return pd.read_parquet(path / f"{tag}.parquet")

    nav = table("nav").set_index("date")
    orders = table("orders")
    events = table("distributions")
    weekly = table("schedule")
    capital = cfg["capital_cny"] * 100
    prior_nav = nav.equity.shift(1, fill_value=capital)
    daily = nav.equity / prior_nav - 1
    returns = index[cfg["benchmark"]].pct_change()
    name = path.parent.name
    results = {}
    for tag, (a, b) in periods.items():
        dates = nav.loc[a:b].index.tolist()
        checked(dates == index.loc[a:b].index.tolist(), "unmatched benchmark dates")
        prior = index.index[index.index.get_loc(dates[0]) - 1]
        ret = daily.loc[a:b].to_numpy()
        base = returns.loc[a:b].to_numpy()
        perf = annual_stats(ret, base, dates, prior)
        samples = nav.loc[a:b]
        deals = orders.loc[orders.date.between(a, b)]
        weeks = weekly.loc[weekly.date.between(a, b)]
        div = events[events.date.between(a, b)] if len(events) else None
        costs = {k: float(deals[k].sum() / 100) for k in ["commission", "stamp", "transfer", "impact"]}
        volume = (deals.filled.abs() * deals.price).groupby(deals.date).sum()
        perf.update(
            start_equity=prior_nav.at[dates[0]] / 100,
            end_equity=samples.equity.iloc[-1] / 100,
            gross_dividends=float(div.gross.sum() / 100) if div is not None else 0.0,
            tax_reserve=float(div.reserve.sum() / 100) if div is not None else 0.0,
            mean_stock_weight=float((samples.market / samples.equity).mean()),
            mean_names=float(samples.positions.mean()),
            max_name=float(samples.max_name.max()),
            max_industry=float(samples.max_sector.max()),
            charges=costs,
            fee_total=sum(costs.values()),
            weeks=len(weeks),
            orders=len(deals),
            fills=int(deals.filled.ne(0).sum()),
            rejection_counts={
                k: int(v) for k, v in deals.loc[deals.filled == 0].reason.value_counts().items()
            },
            fill_rate=ratio(deals.filled.ne(0).sum(), len(deals)),
            below_lot=int(weeks.below_lot.sum()),
            full_targets=float((weeks.target_count == cfg["positions"]).mean())
            if name != "equal"
            else None,
            annual_turnover=float((volume / prior_nav.loc[volume.index]).sum() / 2 / perf["years"]),
            **review_ic(ic, name, a, b),
        )
        if tag in ("validation", "test", "all", "reserved"):
            perf["relative_interval"] = block_interval(ret, base, dates)
        results[tag] = perf
    return results


def gate(result, cfg, segments):
    errors = []
    for tag in segments:
        std = result["standard"][tag]
        if std["total"] <= 0:
            errors.append(f"{tag}:loss")
        if std["total_excess"] <= 0:
            errors.append(f"{tag}:benchmark")
        if std["drawdown"] > cfg["gate"]["max_drawdown"]:
            errors.append(f"{tag}:drawdown")
        if result["double"][tag]["total"] <= 0:
            errors.append(f"{tag}:double")
        if result["prefunded"][tag]["total"] <= 0:
            errors.append(f"{tag}:prefunded")
        if (
            std["full_targets"] is None
            or std["full_targets"] < cfg["gate"]["min_invested_signal_weeks"]
        ):
            errors.append(f"{tag}:basket")
    return errors
