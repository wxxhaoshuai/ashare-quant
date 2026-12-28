"""Same-week comparisons on matured labels. Cash accounts are reported separately."""

import numpy as np
import pandas as pd

from flow import OUT
from flow.archive import SAMPLES, SCENARIOS
from flow.credit import credit
from flow.fundamentals import fundamentals
from flow.learn import CREDIT
from flow.pnl import attribute
from flow.residual import base as book_root
from flow.residual import extended as rules
from growth.collect import checked_file
from ingest import RAW
from reconcile import checked
from regime.portfolio import summarize

COMPARE = [
    ("activity", "price"),
    ("combined", "no_flow"),
    ("combined", "price"),
    ("combined", "no_value"),
    ("combined", "no_sector"),
    ("combined", "no_market"),
    ("residual", "price"),
    ("conditioned", "price"),
    ("conditioned", "combined"),
    ("conditioned", "residual"),
]


def interval(series, width=13, draws=5000):
    v = np.asarray(series, dtype=float)
    n = len(v)
    checked(n >= width and np.isfinite(v).sum() >= width, "完整周不足")
    rng = np.random.default_rng(20261215)
    starts = rng.integers(0, n, (draws, -(-n // width), 1))
    locations = ((starts + np.arange(width)) % n).reshape(draws, -1)[:, :n]
    sub = v[locations]
    ok = np.isfinite(sub).any(axis=1)
    q = np.nanmean(sub[ok], axis=1)
    return {
        "avg": float(np.nanmean(v)),
        "n": int(np.isfinite(v).sum()),
        "positive": int(np.sum(v > 0)),
        "range": np.quantile(q, [0.025, 0.975]).tolist(),
    }


def pressure(z):
    v = z[z.gain.notna()]
    base = v.groupby("t", sort=True).gain.agg(["size", "mean"])
    dates = v.groupby("t", sort=True).execute.first()
    out = pd.DataFrame({"execute": dates, "size": base["size"], "pool": base["mean"]})
    summary = {}
    for code, tag in [(1, "strong"), (-1, "weak"), (0, "mixed")]:
        sub = (
            v[v.label == code]
            .groupby("t", sort=True)
            .gain.agg(["size", "mean"])
            .reindex(base.index)
        )
        out[tag] = sub["mean"]
        out[tag + "_n"] = sub["size"].fillna(0).astype(int)
        excess = sub["mean"] - base["mean"]
        summary[tag] = {
            **interval(excess),
            "observed": int(sub["size"].sum()),
            "raw": float(sub["mean"].mean()),
            "pool": float(base.loc[excess.notna(), "mean"].mean()),
            "eligible": int(z.label.eq(code).sum()),
        }
    summary["contrast"] = interval(out.strong - out.weak)
    summary["weekly"] = int(z.t.nunique())
    summary["valid"] = len(base)
    summary["rows"] = len(z)
    summary["insufficient"] = int(z.label.eq(2).sum())
    summary["matured"] = len(v)
    summary["years"] = []
    for year, g in out.groupby(out.execute.str[:4]):
        summary["years"].append(
            {
                "year": year,
                "strong": float((g.strong - g.pool).mean()),
                "weak": float((g.weak - g.pool).mean()),
                "weeks": int(g.strong.count()),
            }
        )
    return summary, out


def rankings(z):
    keys = list(rules()["groups"])
    f = z[z.gain.notna()].copy()
    ranks = f.groupby("t", sort=True)[keys + ["gain"]].rank()
    diff = ranks - ranks.groupby(f.t).transform("mean")
    norm = diff.pow(2).groupby(f.t).sum()
    cov = diff.mul(diff.gain, axis=0).groupby(f.t).sum()
    ic = cov[keys] / np.sqrt(norm[keys].mul(norm.gain, axis=0))
    checked(np.isfinite(ic).all().all(), "常数评分或证券数不足")
    pairs = {a + "-" + b: interval(ic[a] - ic[b]) for a, b in COMPARE}
    res = {k: interval(ic[k]) for k in keys}
    return {"arms": res, "pairs": pairs}, ic


def snapshot(m, z):
    stocks = z.loc[z["sample"] == "snapshot"].reset_index(drop=True)
    day = stocks.signal.iloc[0]
    basics = pd.read_parquet(checked_file(RAW / "basic.parquet")).set_index("code")
    stocks["name"] = stocks.code.map(basics.code_name)
    checked(
        stocks.name.notna().all()
        and stocks.signal.eq(m.last).all()
        and stocks.code.is_unique
        and stocks.execute.eq("").all(),
        "末周名单有缺失",
    )
    stocks["code_rank"] = stocks.combined.rank(ascending=False, method="min").astype(
        int
    )
    stocks["rel_sum"] = stocks.combined - stocks.combined.mean()
    stocks["rel_avg"] = stocks.combined.mean()
    for key in CREDIT:
        stocks["rel_" + key] = stocks[key] - stocks[key].mean()
    np.testing.assert_allclose(
        stocks[["rel_" + k for k in CREDIT]].sum(axis=1),
        stocks.rel_sum,
        atol=1e-10,
        rtol=0,
    )
    actual = fundamentals(stocks)
    fin, summary, daily = credit(m, stocks)
    stocks = pd.concat([stocks, actual], axis=1).merge(
        fin, on="code", validate="one_to_one"
    )
    checked(
        stocks.fin_known.lt(day).all() and summary["last"] < day,
        "最新财报或融资日期晚于信号",
    )
    stocks["both"] = (
        (stocks.label == 1) & (stocks.financing == 1) & (stocks.sensitivity == 1)
    )
    summary.update(
        {
            "aligned": int(stocks.both.sum()),
            "overlap": int(((stocks.label == 1) & (stocks.financing == 1)).sum()),
            "high": int((stocks.financing == 1).sum()),
            "strong": int((stocks.label == 1).sum()),
            "weak": int((stocks.label == -1).sum()),
            "mixed": int((stocks.label == 0).sum()),
            "incomplete": int((stocks.label == 2).sum()),
            "yoy": int(stocks.profit_delta.notna().sum()),
            "active": int((stocks.balance_state == 1).sum()),
            "higher": int((stocks.balance_state == 1)[stocks.both].sum()),
            "unconfirmed": int((stocks.balance_state == 2)[stocks.both].sum()),
            "price_dates": [
                [m.days[i], m.days[i + 4]]
                for i in range(len(m.days) - 20, len(m.days), 5)
            ],
        }
    )
    stocks = stocks.sort_values(["code_rank", "code"], kind="stable").reset_index(
        drop=True
    )
    # Visual evidence covers all 20 sessions. Avoid disclosing any outcome in this table.
    p = m.panel
    ids = np.asarray([p.j[c] for c in stocks.code])
    dates = m.days[-20:]
    h, l, c, pre, amount = (a[-20:, ids].T for a in (p.h, p.low, p.c, p.prev, p.amount))
    marks = pd.DataFrame(
        {
            "code": np.repeat(stocks.code.to_numpy(), 20),
            "date": np.tile(dates, len(ids)),
            "high": h.ravel(),
            "low": l.ravel(),
            "close": c.ravel(),
            "reference": pre.ravel(),
            "amount": amount.ravel(),
            "active": p.active[-20:, ids].T.ravel(),
        }
    )
    checked(scoring_coverage(stocks), "评级缺失")
    return stocks.drop(columns=["gain"]), summary, daily, marks


def scoring_coverage(stocks):
    return (
        stocks.score.between(0, 100).all()
        and stocks.fin_known.lt(stocks.signal).all()
        and stocks.code_rank.between(1, len(stocks)).all()
    )


def analyze(z):
    p0, p1, weekly = {}, {}, []
    for sample in SAMPLES:
        f = z[z["sample"] == sample]
        p0[sample], by_week = pressure(f)
        p1[sample], ic = rankings(f)
        checked(by_week.index.equals(ic.index), "价量与评分周不齐")
        data = by_week.join(ic.add_prefix("ic_"))
        data["sample"] = sample
        weekly.append(data.reset_index())
    return p0, p1, pd.concat(weekly, ignore_index=True)


def account_view(books, root=OUT):
    cfg = rules()
    result = {}
    accounts, windows, navs = [], [], []
    for sample in SAMPLES:
        result[sample] = {}
        for key, title in cfg["groups"].items():
            result[sample][key] = {}
            for scenario in SCENARIOS:
                group = books[sample][key][scenario]
                r = group["full"]
                trials = group["trials"]
                s = summarize(trials) if trials else {}
                info = {
                    "sample": sample,
                    "arm": key,
                    "name": title,
                    "scenario": scenario,
                }
                base = {
                    **info,
                    **{
                        k: r[k]
                        for k in [
                            "first",
                            "last",
                            "end_fen",
                            "total",
                            "cagr",
                            "drawdown",
                            "average_weight",
                            "cost_fen",
                            "fills",
                            "orders",
                            "start_fen",
                            "turnover",
                            "sharpe",
                        ]
                    },
                    "open_dd": r["risk"]["drawdown"],
                    "upper": r["risk"]["upper"],
                    "within": r["risk"]["within"],
                    "upper_within": r["risk"]["upper_within"],
                    "peak": r["risk"]["peak"][0],
                    "trough": r["risk"]["trough"][0],
                    "n": len(trials),
                    "hits": len(s["hits"]) if trials else None,
                    "cash": s.get("cash_hits"),
                    "conservative": s.get("conservative"),
                    "median": s.get("median"),
                    "disjoint": len(s["disjoint"]) if trials else None,
                    "fixed": s.get("fixed_hits"),
                    "loss": s.get("losses"),
                    "best": max((t["total"] for t in trials), default=None),
                    "worst": min((t["total"] for t in trials), default=None),
                }
                accounts.append(base)
                for t in trials:
                    windows.append(
                        {
                            **info,
                            **{
                                v: t[v]
                                for v in (
                                    "key",
                                    "first",
                                    "last",
                                    "fixed",
                                    "end_fen",
                                    "total",
                                    "drawdown",
                                    "cost_fen",
                                    "average_weight",
                                    "touch",
                                    "doubled",
                                    "qualified",
                                    "conservative",
                                    "cash_goal",
                                    "exit_day",
                                )
                            },
                            "open_dd": t["risk"]["drawdown"],
                            "upper": t["risk"]["upper"],
                        }
                    )
                book = book_root(root, key) / "ledgers" / sample / key / scenario
                pnl = attribute(book)
                checked(
                    pnl["end_fen"] == r["end_fen"]
                    and pnl["cost_fen"] == r["cost_fen"]
                    and pnl["max_difference_fen"] == 0,
                    "逐日损益归因不符",
                )
                base.update(
                    {k: pnl[k] for k in ("price_fen", "dividend_fen", "net_fen")}
                )
                path = pd.read_parquet(book / "nav.parquet")
                checked(
                    path.equity.iloc[-1] == r["end_fen"]
                    and path.date.is_monotonic_increasing,
                    "净值序列与期末不符",
                )
                navs.append(
                    path[
                        ["date", "equity", "market", "cash", "receivable", "positions"]
                    ].assign(**info)
                )
                by_year = []
                prior = r["start_fen"]
                for year, block in path.groupby(path.date.str[:4]):
                    end = int(block.equity.iloc[-1])
                    by_year.append([year, end / prior - 1])
                    prior = end
                result[sample][key][scenario] = {
                    **base,
                    "pnl": pnl,
                    "equity": [r["start_fen"], *path.equity.tolist()],
                    "years": by_year,
                    "windows": [
                        [
                            t["key"],
                            t["total"],
                            t["risk"]["drawdown"],
                            t["qualified"],
                            t["risk"]["upper"],
                        ]
                        for t in trials
                    ],
                }
        result[sample]["dates"] = [r["anchor"], *path.date.tolist()]
    return (
        result,
        pd.DataFrame(accounts),
        pd.DataFrame(windows),
        pd.concat(navs, ignore_index=True),
    )
