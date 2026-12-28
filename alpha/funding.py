"""Predeclared lagged financing activity. No buyer identity is inferred."""

import numpy as np
import pandas as pd

from alpha import OLD, ROOT, credit_source
from alpha.common import guard, read, sha
from alpha.daily import ratio

FUNDING = {
    "f_fraction": ("融资参与度", "20日融资买入总额除以同期成交总额", 1),
    "f_change": ("融资升温", "近5日融资参与度减去此前15日融资参与度", 1),
    "f_steady": ("持续融资参与", "把20日分为四段，取各段融资参与度的最小值", 1),
    "f_quiet": (
        "缩量融资参与",
        "成交额低于窗口均额的日子，合计融资买入额除以这些日子的成交总额",
        1,
    ),
    "f_surge": ("融资突发集中", "最大单日融资买入额占20日融资买入总额的比例", -1),
    "f_balance": (
        "融资余额变化",
        "20日融资余额变化除以成交总额，沪市逐日差异超100元时停用",
        1,
    ),
    "f_joint": (
        "增仓与收高",
        "取融资余额净增加额的正部除以成交总额，再乘以同期成交额加权收盘位置",
        1,
    ),
}
HISTORY = ROOT / "data/flow/financing_history"
OBS = OLD / "exchange/observations.parquet"


def load_history(deep=False):
    """Check both archives, including retrievable raw file hashes. Never fetch here."""
    from flow import history_source
    from flow.margin import sessions

    stamp = read(credit_source.STAMP)
    guard(
        stamp["values"] == sha(credit_source.PRICES)
        and stamp["detail_alert_yuan"] == 100,
        "扩展融资表或阈值变化",
    )
    if deep:
        earlier, _ = credit_source.collect(verify=True)
        later, prior = history_source.build(verify=True)
    else:
        m = credit_source.parser()
        days = sessions(credit_source.START, credit_source.STOP)
        guard(m.resources(days) == stamp["files"], "早期融资原件或收据变化")
        earlier = pd.read_parquet(credit_source.PRICES)
        guard(
            stamp
            == dict(
                m.metadata(stamp["files"], days, earlier, stamp["days"]),
                values=sha(credit_source.PRICES),
            ),
            "早期融资摘要变化",
        )
        later, prior = history_source.read()
    guard(
        prior["detail_alert_yuan"] == 100 and prior["first"] == "2024-12-04",
        "既有融资口径变化",
    )
    data = pd.concat([earlier, later], ignore_index=True)
    dates = sessions(credit_source.START, prior["as_of"])
    guard(
        len(dates) == 1220
        and data.date.unique().tolist() == dates
        and not data.duplicated(["date", "code"]).any(),
        "融资明细日期不完整或重复",
    )
    guard(
        (data.buy >= 0).all()
        and (data.balance >= 0).all()
        and data.repay.isna().eq(data.code.str.startswith("sz.")).all(),
        "融资金额或偿还字段异常",
    )
    meta = {
        "extension": sha(credit_source.STAMP),
        "history": sha(HISTORY / "manifest.json"),
        "sources": stamp["sources"],
        "days": len(dates),
        "first": dates[0],
        "last": dates[-1],
        "rows": len(data),
        "codes": int(data.code.nunique()),
        "files": len(stamp["files"]) + len(prior["files"]),
        "extend_days": len(stamp["days"]),
        "extend_rows": len(earlier),
        "missing_repay": int(data.repay.isna().sum()),
    }
    return data, meta


def _grid(values, p, start, stop):
    sub = values.loc[values.code.isin(p.codes) & values.date.between(start, stop)]
    guard(not sub.duplicated(["date", "code"]).any(), "融资标的重复")
    r = sub.date.map(p.t).to_numpy()
    c = sub.code.map(p.j).to_numpy()
    guard(np.isfinite(r).all() and np.isfinite(c).all(), "融资日期或代码无法对齐日线")

    def mat(field):
        x = np.full((len(p.days), len(p.codes)), np.nan)
        x[r, c] = sub[field].to_numpy(float, na_value=np.nan)
        return x

    return mat("buy"), mat("balance"), mat("repay")


def _window(p, t, j, tables):
    day = np.asarray(p.days)
    prev = (t[:, None] + np.arange(-21, 0), j[:, None])
    slot = (t[:, None] + np.arange(-20, 0), j[:, None])
    buy, bal, repay = tables[0][slot], tables[1][prev], tables[2][slot]
    amount = p.amount[slot]
    active = np.isfinite(amount) & (amount > 0)
    notional = np.isfinite(buy)
    bad_buy = (notional & active & ((buy > amount + 0.5) | (buy < 0))).any(axis=1)
    enough = (active & notional).all(1) & ~bad_buy
    guard((~np.isfinite(bal) | (bal >= 0)).all(), "融资余额为负")
    sh = np.char.startswith(np.asarray(p.codes[j], dtype=str), "sh.")
    residual = np.diff(bal, axis=1) - buy + repay
    alert = sh & (np.abs(residual) > 100).any(axis=1)
    complete = np.isfinite(bal).all(1) & (~sh | np.isfinite(residual).all(1))
    net = np.where(complete & ~alert, bal[:, -1] - bal[:, 0], np.nan)

    def blocks(field):
        return field.reshape(-1, 4, 5).sum(axis=2)

    cash = blocks(buy)
    traded = blocks(amount)
    total = traded.sum(1)
    frac = ratio(cash, traded)
    quiet = amount < amount.mean(1)[:, None]
    h, l, c = [v[slot].astype(float) for v in (p.h, p.low, p.c)]
    clv = np.divide(2 * c - h - l, h - l, out=np.zeros_like(h), where=h > l)
    position = ratio((amount * clv).sum(1), total)
    output = {
        "f_fraction": ratio(cash.sum(1), total),
        "f_change": frac[:, -1] - ratio(buy[:, :15].sum(1), amount[:, :15].sum(1)),
        "f_steady": frac.min(1),
        "f_quiet": ratio((buy * quiet).sum(1), (amount * quiet).sum(1)),
        "f_surge": ratio(buy.max(1), cash.sum(1)),
        "f_balance": ratio(net, total),
        "f_joint": ratio(np.maximum(0, net), total) * position,
    }
    guard(
        list(output) == list(FUNDING) and np.all(day[t - 1] < day[t]),
        "融资因子或日期错误",
    )
    out = pd.DataFrame({k: np.where(enough, v, np.nan) for k, v in output.items()})
    guard(not np.isinf(out.to_numpy()).any(), "融资因子出现无穷值")
    out["_credit_first"] = day[t - 20]
    out["_credit_last"] = day[t - 1]
    out["_credit_alert"] = alert
    out["_credit_bad_buy"] = bad_buy
    out["_credit_bal"] = net
    out["_credit_gaps"] = (~notional).sum(1)
    out["_credit_halts"] = (~active).sum(1)
    for i in range(4):
        out[f"_fraction{i + 1}"] = np.where(enough, frac[:, i], np.nan)
    return out


def _legacy(rows, extra):
    guard(
        sha(OBS) == read(OLD / "exchange/complete.json")["files"][OBS.name],
        "既有逐股融资凭证变化",
    )
    obs = pd.read_parquet(OBS)
    keys = ["signal", "code"]
    guard(rows[keys].reset_index(drop=True).equals(obs[keys]), "融资比较样本不同")
    for ours, old in [
        ("_credit_first", "credit_first"),
        ("_credit_last", "credit_last"),
        ("_credit_alert", "balance_alert"),
        ("_credit_bal", "balance_delta"),
        ("_credit_gaps", "missing_fin_days"),
        ("_credit_halts", "missing_price_days"),
        ("f_fraction", "buy_share"),
        ("f_change", "share_shift"),
    ] + [(f"_fraction{i}", f"share{i}") for i in range(1, 5)]:
        a, b = extra[ours].to_numpy(), obs[old].to_numpy()
        if a.dtype.kind in ("O", "U", "b"):
            guard(np.array_equal(a, b), "融资状态与独立原流程不一致 " + ours)
        else:
            np.testing.assert_allclose(
                a, b, rtol=1e-13, atol=1e-15, equal_nan=True, err_msg=ours
            )
    return len(obs)


def build(values, p, rows, *, compare=True):
    """Buy intensity uses exactly t-20..t-1. The extra day is balance-only."""
    ix = np.flatnonzero(rows.signal.to_numpy() >= "2021-12-31")
    take = rows.iloc[ix]
    t, j = take.t.to_numpy(), take.j.to_numpy()
    guard(
        len(ix) > 0
        and t.min() >= 21
        and np.array_equal(take.signal, np.asarray(p.days)[t])
        and np.array_equal(take.code, p.codes[j]),
        "融资行或交易时钟错位",
    )
    start, stop = p.days[t.min() - 21], p.days[t.max() - 1]
    guard(
        set(p.days[t.min() - 21 : t.max()]) <= set(values.date.unique()),
        "融资历史缺整日",
    )
    tables = _grid(values, p, start, stop)
    z = pd.concat(
        [
            _window(p, t[k : k + 4096], j[k : k + 4096], tables)
            for k in range(0, len(ix), 4096)
        ],
        ignore_index=True,
    )
    prior = _legacy(take, z) if compare and take["sample"].eq("recent").any() else 0
    audit = {
        "signal_first": take.signal.min(),
        "signal_last": take.signal.max(),
        "old_check_rows": prior,
        "rows": len(z),
        "balance_alerts": int(z._credit_alert.sum()),
        "bad_buy": int(z._credit_bad_buy.sum()),
        "complete_buy": int(z.f_fraction.count()),
        "complete_balance": int(z.f_balance.count()),
        "lagged_from": start,
        "lagged_through": stop,
        "weeks": int(take.signal.nunique()),
    }
    z.index = ix
    out = z[
        [
            *FUNDING,
            "_credit_first",
            "_credit_last",
            "_credit_alert",
            "_credit_gaps",
            "_credit_halts",
            "_credit_bad_buy",
        ]
    ].reindex(range(len(rows)))
    for col in ("_credit_alert", "_credit_bad_buy"):
        out[col] = out[col].astype("boolean")
    return out, audit
