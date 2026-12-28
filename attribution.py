"""No re-fitting. Exact attribution and an exposure-matched reference for audited books."""

import argparse
import json
from collections import Counter

import pandas as pd

from evaluation import latest
from ingest import DATA, ROOT, sha, write_json
from reconcile import checked


def diagnostics(holdout=False, name="defensive", scenario="standard"):
    file = latest(holdout)
    metadata = json.loads(file.read_bytes())
    folder = file.parent / name / scenario
    audited = json.loads((file.parent / "audit.json").read_bytes())
    checked(audited[f"{name}/{scenario}"]["max_difference_fen"] == 0, "unaudited ledger")
    digests = json.loads((folder / "reconciliation.json").read_bytes())["files"]

    def table(key):
        f = folder / f"{key}.parquet"
        checked(sha(f) == digests[key], "modified ledger")
        return pd.read_parquet(f)

    daily = table("nav").set_index("date")
    orders, actions, holdings = map(table, ["orders", "distributions", "holdings"])
    buy_sell = Counter()
    fees = Counter()
    net_dividend = Counter()
    positions = Counter()
    conversions = (
        {row["old"]: row["new"] for row in json.loads((ROOT / "conversions.json").read_bytes())}
        if holdout
        else {}
    )

    def line(code):
        return conversions.get(code, code)

    for r in orders.itertuples():
        if r.filled:
            c = line(r.code)
            buy_sell[c] -= r.filled * r.price
            fees[c] += r.impact + r.commission + r.stamp + r.transfer
    for e in actions.itertuples():
        net_dividend[line(e.code)] += e.gross - e.reserve
    for h in holdings[holdings.date == daily.index[-1]].itertuples():
        positions[line(h.code)] += h.value
    per_name = []
    for c in sorted(set(buy_sell) | set(net_dividend) | set(positions)):
        price = buy_sell[c] + positions[c]
        net = price + net_dividend[c] - fees[c]
        per_name.append(
            dict(
                code=c,
                price_fen=price,
                net_distributions_fen=net_dividend[c],
                cost_fen=fees[c],
                pnl_fen=net,
                closing_position_fen=positions[c],
            )
        )
    frame = pd.DataFrame(per_name).sort_values("pnl_fen", ascending=False)
    initial = metadata["config"]["capital_cny"] * 100
    pnl = int(daily.equity.iloc[-1]) - initial
    checked(int(frame.pnl_fen.sum()) == pnl, "contribution totals do not balance")
    holdings_days = daily.index
    ret = daily.equity / daily.equity.shift(1, fill_value=initial) - 1
    idx = pd.read_parquet(DATA / ("benchmarks_all.parquet" if holdout else "benchmarks.parquet"))
    market = idx.H00300.pct_change().loc[holdings_days]
    weight = (daily.market / daily.equity).shift(1, fill_value=0)
    checked(market.notna().all() and weight.between(0, 1).all(), "invalid reference portfolio")
    matched = float((1 + market * weight).prod() - 1)
    cum = float((1 + ret).prod() - 1)
    bench = float((1 + market).prod() - 1)
    # Hold the TRI at the preceding close's invested fraction. No trading costs in this comparator.
    ex_matched = cum - matched
    path = pd.concat([pd.Series([initial]), daily.equity], ignore_index=True)
    window = path.pct_change(242).dropna()
    drawdown = 1 - daily.equity / daily.equity.cummax().clip(lower=initial)
    underwater = (drawdown > 1.0e-12).astype(int)
    streak = int(underwater.groupby((1 - underwater).cumsum()).sum().max())
    df = pd.DataFrame({"account": ret, "index": market, "matched": weight * market})
    sections = {}
    for key, (a, b) in metadata["periods"].items():
        section = df.loc[a:b]
        s = metadata["results"][name][scenario][key]
        profits = round(s["end_equity"] - s["start_equity"], 2)
        net_div = round(s["gross_dividends"] - s["tax_reserve"], 2)
        paid = round(s["fee_total"], 2)
        residual = round(profits + paid - net_div, 2)
        proxy = float((1 + section.matched).prod() - 1)
        account = float((1 + section.account).prod() - 1)
        idxret = float((1 + section["index"]).prod() - 1)
        checked(
            abs(idxret - s["benchmark_total"]) < 1e-10 and abs(account - s["total"]) < 1e-10,
            "period disagrees",
        )
        a_nav = pd.Series([1.0, *(1 + section.account).cumprod()], dtype="float64")
        dipped = (a_nav < a_nav.cummax() - 1.0e-12).astype(int)
        rolling = a_nav.pct_change(242).dropna()
        mret = (1 + section.account).groupby(section.index.str[:7]).prod() - 1
        sections[key] = dict(
            profit=profits,
            price=residual,
            distribution=net_div,
            cost=paid,
            proxy=proxy,
            proxy_vs_index=proxy - idxret,
            account_vs_proxy=account - proxy,
            before_cost=(profits + paid) / s["start_equity"],
            positive=int((mret > 0).sum()),
            months=len(mret),
            worst_month=mret.idxmin(),
            worst_return=float(mret.min()),
            streak=int(dipped.groupby((1 - dipped).cumsum()).sum().max()),
            worst_242=float(rolling.min()) if len(rolling) else None,
        )
    full = sections["reserved" if holdout else "all"]
    checked(round(full["price"] * 100) == int(frame.price_fen.sum()), "attribution by period disagrees")
    by_month = df.add(1).groupby(df.index.str[:7]).prod() - 1
    positives = float(frame.loc[frame.pnl_fen > 0, "pnl_fen"].sum())
    roll_months = by_month.to_dict(orient="index")
    sign = int((frame.pnl_fen > 0).sum())
    result = dict(
        phase=metadata["phase"],
        book=name,
        version=metadata["run_id"],
        total=cum,
        gross_price_pnl=float(frame.price_fen.sum() / 100),
        net_distributions=float(frame.net_distributions_fen.sum() / 100),
        transaction_cost=float(frame.cost_fen.sum() / 100),
        net_pnl=pnl / 100,
        top5_of_positive=float(frame.pnl_fen.clip(lower=0).head(5).sum() / positives)
        if positives
        else None,
        distinct_stock_lines=len(frame),
        positive_stock_lines=sign,
        conversions=int((actions.kind == "conversion_out").sum()) if len(actions) else 0,
        benchmark=bench,
        exposure_matched_benchmark=matched,
        excess_to_matched=ex_matched,
        positive_months=int((by_month.account > 0).sum()),
        months=len(by_month),
        worst_month=by_month.account.idxmin(),
        worst_month_return=float(by_month.account.min()),
        best_month=by_month.account.idxmax(),
        best_month_return=float(by_month.account.max()),
        longest_underwater_sessions=streak,
        worst_242_sessions=float(window.min()) if len(window) else None,
        negative_rolling_fraction=float((window < 0).mean()) if len(window) else None,
        daily_beta=float(ret.cov(market) / market.var()),
        monthly=roll_months,
        sections=sections,
    )
    folder_ = folder / "diagnostics"
    folder_.mkdir(exist_ok=True)
    frame.to_parquet(folder_ / "contributions.parquet", index=False)
    write_json(folder_ / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    result = diagnostics(a.holdout)
    print({k: v for k, v in result.items() if k not in ("monthly", "sections")})
