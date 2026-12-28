"""Independent daily ETF diagnostic using the existing execution and 24-month goal rules."""

import argparse
import importlib.util
import json
from collections import defaultdict
from dataclasses import asdict
from statistics import median

import numpy as np
import pandas as pd

import etf
from evaluation import OUT, check_lock
from growth.design import design
from growth.goals import calendar_trials, track
from ingest import ROOT, sha
from reconcile import checked

STUDY = ROOT.parent / "quxian_study"
PLAN = ROOT / "growth/plan.json"
FOLDER = OUT / "quxian"
REPORT = ROOT / "reports/quxian.html"
FIRST, LAST = "2021-01-01", "2024-12-31"
RULES = {
    "tier": "分档版",
    "and": "严格确认版",
    "light": "两成持有",
    "hold": "近满仓持有",
}
CASES = {"standard": "标准费用", "double": "双倍费用", "prefunded": "仅用已有现金"}


def inputs(df):
    spec = importlib.util.spec_from_file_location("quxian_source", STUDY / "study.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    hashes = json.loads((STUDY / "results/sources.json").read_bytes())
    names = [s + ".csv" for s in study.symbols] + ["star.json"]
    checked({n: sha(study.CACHE / n) for n in names} == hashes, "study source changed")
    frames = []
    for symbol in study.symbols:
        frame = pd.read_csv(study.CACHE / (symbol + ".csv"), index_col="date").loc[
            FIRST:LAST
        ]
        checked(frame.code.eq(symbol).all() and frame.amount.gt(0).all(), symbol)
        frames.append(frame)
    days = json.loads((study.CACHE / "star.json").read_bytes())["data"]["sh000688"][
        "day"
    ]
    frames.append(
        pd.DataFrame(
            [r[:5] for r in days if FIRST <= r[0] <= LAST],
            columns=["date", "open", "close", "high", "low"],
        )
        .set_index("date")
        .astype(float)
    )
    raw = df.loc[FIRST:LAST]
    checked(
        len(raw) == 969 and raw.index.is_unique and raw.index.is_monotonic_increasing,
        "calendar",
    )
    for f in frames:
        p = f[["low", "high", "open", "close"]]
        checked(
            f.index.equals(raw.index)
            and np.isfinite(p).all().all()
            and p.gt(0).all().all()
            and (f.low <= p[["open", "close"]].min(axis=1) + 1e-5).all()
            and (f.high >= p[["open", "close"]].max(axis=1) - 1e-5).all(),
            "bad source price or date",
        )
    adj = frames[4]
    np.testing.assert_allclose(
        adj.close / adj.preclose, raw.close / raw.preclose, rtol=1e-7
    )
    x = study.features(frames)
    # Recalculate truncated histories before any target state is built.
    for n in (31, 240, 490, 722, 968):
        pd.testing.assert_frame_equal(
            x.iloc[:n], study.features([f.iloc[:n] for f in frames])
        )
    return study, x, hashes


def levels(study, x, trial, rule):
    # Keep observable technical history, restart the state machine with no position.
    part = x.loc[trial.anchor : trial.last]
    target = study.targets(part, rule)
    checked(target.isin([0, 0.2, 0.5, 0.9]).all(), "invalid target")
    return (target * 100).round().astype(int).to_dict()


def simulate(tape, divs, trial, rule, scale, signals):
    cash = equity = etf.CAPITAL
    shares = uninvested = previous = desired = 0
    passive = rule in ("hold", "light")
    due = defaultdict(int)
    rows = []
    for day, signal, prior, opening, ref, close, capacity, weekly in tape:
        if day < trial.first or day > trial.last:
            continue
        if passive:
            pct = 98 if rule == "hold" else 20
            wanted = 0
            if weekly:
                wanted = etf.intent("hold", equity, shares, prior, True, uninvested)
                if not shares and rule == "light":
                    wanted = equity * pct // 100 * 10 // prior // etf.LOT * etf.LOT
        else:
            pct = signals.get(signal, 0) if signal < FIRST else signals[signal]
            if pct != previous:
                desired = equity * pct // 100 * 10 // prior // etf.LOT * etf.LOT
            previous = pct
            wanted = desired - shares
        mills, pay = divs.get(day, (0, None))
        earned = etf.turnover(shares, mills) if mills else 0
        if earned:
            due[pay] += earned
        qty, cost, reason = etf.fill(
            wanted, opening, ref, cash, shares, capacity, scale
        )
        net = qty * opening // 10
        cash -= net + cost
        checked(cash >= 0, "prefunding")
        if passive and shares:
            uninvested = max(0, uninvested - net - cost)
        shares += qty
        paid = due.pop(day, 0)
        cash += paid
        uninvested += paid
        market = etf.turnover(shares, close)
        pending = sum(due.values())
        equity = cash + pending + market
        rows.append(
            {
                "date": day,
                "signal": signal if weekly or not passive else "",
                "target_pct": pct,
                "wanted": wanted,
                "filled": qty,
                "reason": reason,
                "price_mills": opening,
                "turnover": abs(net),
                "fee": cost,
                "capacity": capacity,
                "earned": earned,
                "paid": paid,
                "pending": pending,
                "cash": cash,
                "shares": shares,
                "market": market,
                "equity": equity,
            }
        )
    checked(not due, "pending dividend")
    return pd.DataFrame(rows)


def audit(rows, df, divs, trial, scale, passive):
    """Independent vector reconciliation in fen from fills and the external dividend calendar."""
    raw = df.loc[trial.first : trial.last]
    checked(rows.date.tolist() == raw.index.tolist(), "missing session")
    if passive:
        etf.verify(rows, df, divs, scale)
        return
    checked(
        rows.signal.tolist() == df.loc[trial.anchor : trial.last].index[:-1].tolist(),
        "lookahead",
    )
    q = rows.filled.to_numpy()
    shares = q.cumsum()
    px = raw.open.to_numpy(dtype=np.int64)
    net = q * px // 10
    amount = np.abs(net)
    cfg = etf.CONFIGURATION
    commission = np.maximum(
        cfg["commission_floor_cny"] * 100,
        (amount * cfg["commission_bps"] + 5000) // 10000,
    )
    fees = np.where(
        amount > 0,
        scale * (commission + (amount * cfg["slippage_bps"] + 5000) // 10000),
        0,
    )
    earned = np.zeros_like(net)
    paid = np.zeros_like(net)
    for d, (mills, pay) in divs.items():
        if d in raw.index:
            k = raw.index.get_loc(d)
            earned[k] = (shares[k] - q[k]) * mills // 10
            paid[raw.index.get_loc(pay)] += earned[k]
    pending = (earned - paid).cumsum()
    cash = etf.CAPITAL + (paid - net - fees).cumsum()
    market = shares * raw.close.to_numpy(dtype=np.int64) // 10
    checked(
        (q % etf.LOT == 0).all()
        and (shares >= 0).all()
        and (cash >= paid).all()
        and (amount <= rows.capacity).all()
        and (np.abs(q) <= rows.wanted.abs()).all()
        and (q * rows.wanted >= 0).all(),
        "invalid fill",
    )
    for name, val in {
        "price_mills": px,
        "turnover": amount,
        "fee": fees,
        "shares": shares,
        "earned": earned,
        "paid": paid,
        "pending": pending,
        "cash": cash,
        "market": market,
        "equity": cash + market + pending,
    }.items():
        checked(np.array_equal(rows[name], val), f"account mismatch {name}")


def run():
    check_lock()
    cfg = design()
    goal = cfg["goal"]
    checked(
        goal == {"months": 24, "multiple": 2, "max_drawdown": 0.25}
        and cfg["last"] == LAST
        and cfg["capital_cny"] * 100 == etf.CAPITAL == 100000000
        and cfg["scenarios"] == list(CASES)
        and etf.CONFIGURATION["max_weight"] == 0.98,
        "project conventions changed",
    )
    df = etf.prices()
    divs = etf.actions(df)
    study, x, hashes = inputs(df)
    days = df.index.tolist()
    full, trials = calendar_trials(days, {**cfg, "first": FIRST})
    checked(
        len(trials) == 25 and sum(t.fixed for t in trials) == 2, "wrong monthly starts"
    )
    weeks = set(etf.weekly_indices(days))
    adv = df.amount.rolling(20).mean()
    tape = [
        (
            day,
            days[i - 1],
            int(df.close.iloc[i - 1]),
            int(df.open.iloc[i]),
            int(df.preclose.iloc[i]),
            int(df.close.iloc[i]),
            etf.fen(float(adv.iloc[i - 1]) * etf.CONFIGURATION["max_order_adv"]),
            i - 1 in weeks,
        )
        for i, day in enumerate(days)
        if FIRST <= day <= LAST
    ]
    records = []
    ledgers = []
    for trial in [full, *trials]:
        for rule in RULES:
            signals = levels(study, x, trial, rule) if rule in ("tier", "and") else None
            for case, scale in (("standard", 1), ("double", 2)):
                rows = simulate(tape, divs, trial, rule, scale, signals)
                audit(rows, df, divs, trial, scale, signals is None)
                if trial == full:
                    if rule == "hold":
                        ref = etf.run_account(df, divs, "comparison", "hold", scale)
                        pd.testing.assert_frame_equal(
                            rows[ref.columns.drop(["trend", "capacity"])],
                            ref.drop(columns=["trend", "capacity"]),
                        )
                    ledgers.append(rows.assign(rule=rule, scenario=case))
                stats = track(
                    [trial.anchor, *rows.date],
                    [etf.CAPITAL, *rows.equity],
                    goal,
                    full=trial == full,
                )
                rec = dict(
                    rule=rule,
                    scenario=case,
                    **asdict(trial),
                    **stats,
                    exposure=float((rows.market / rows.equity).mean()),
                    trades=int(rows.filled.ne(0).sum()),
                    fee_fen=int(rows.fee.sum()),
                    dividends_fen=int(rows.earned.sum()),
                    unfilled=int(rows.filled.ne(rows.wanted).sum()),
                )
                records.append(rec)
                # Exactly one asset and at most one order per date. No same-day sales can finance buys.
                if scale == 1:
                    records.append({**rec, "scenario": "prefunded"})
    return records, pd.concat(ledgers, ignore_index=True), hashes


def summarize(records):
    stats = []
    for case in CASES:
        for rule in RULES:
            group = [r for r in records if r["rule"] == rule and r["scenario"] == case]
            full, *rolling = group
            checked(full["key"] == "full" and len(rolling) == 25, "missing accounts")
            fixed = [r for r in rolling if r["fixed"]]
            light = {
                r["key"]: r["total"]
                for r in records
                if r["rule"] == "light" and r["scenario"] == case
            }
            gains = [r["total"] for r in rolling]
            stats.append(
                {
                    "rule": rule,
                    "scenario": case,
                    "full": full,
                    "windows": len(rolling),
                    "hits": sum(r["hit"] for r in rolling),
                    "within": sum(r["within"] for r in rolling),
                    "positive": sum(v > 0 for v in gains),
                    "best": max(gains),
                    "median": median(gains),
                    "worst": min(gains),
                    "fixed_returns": [r["total"] for r in fixed],
                    "fixed_hits": sum(r["hit"] for r in fixed),
                    "beat_light": sum(r["total"] > light[r["key"]] for r in rolling),
                }
            )
    return stats


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers.split())
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render(stats, records):
    base = stats[: len(RULES)]
    hits = [s["hits"] for s in base[:2]]
    headline = f"分档版有 {hits[0]} 个窗口达标，严格确认版有 {hits[1]} 个窗口达标"
    panels = []
    for case, label in CASES.items():
        results = [s for s in stats if s["scenario"] == case]
        full = [s["full"] for s in results]
        continuous = table(
            "策略 期末万元 累计收益 年化收益 最大回撤 日均仓位 成交笔数 费用含滑点（元）",
            [
                [
                    RULES[r["rule"]],
                    f"{r['end_fen'] / 1e6:.2f}",
                    f"{r['total']:+.2%}",
                    f"{r['cagr']:+.2%}",
                    f"{r['drawdown']:.2%}",
                    f"{r['exposure']:.2%}",
                    r["trades"],
                    f"{r['fee_fen'] / 100:,.2f}",
                ]
                for r in full
            ],
        )
        rolling = table(
            "策略 达标 盈利 回撤合格 最差收益 中位收益 最好收益 2021–22 2023–24",
            [
                [
                    RULES[s["rule"]],
                    f"{s['hits']}/25",
                    s["positive"],
                    s["within"],
                    *[
                        f"{v:+.2%}"
                        for v in (
                            s["worst"],
                            s["median"],
                            s["best"],
                            *s["fixed_returns"],
                        )
                    ],
                ]
                for s in results
            ],
        )
        panels.append(
            f"<details {'open' if case == 'standard' else ''}><summary>{label}</summary>"
            f"<h3>连续持有一个账户 · 2021 至 2024 年</h3>{continuous}"
            f"<h3>每月新开账户 · 25 个两年窗口</h3>{rolling}</details>"
        )
    by_key = {(r["key"], r["rule"]): r for r in records if r["scenario"] == "standard"}
    detail = []
    for (key, rule), r in by_key.items():
        if rule != "tier" or key == "full":
            continue
        group = [by_key[key, k] for k in RULES]
        detail.append(
            [
                r["first"] + " 至 " + r["last"] + (" ★" if r["fixed"] else ""),
                *[f"{t['total']:+.2%} / {t['drawdown']:.2%}" for t in group],
            ]
        )
    monthly = table("首末交易日 " + " ".join(RULES.values()), detail)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>曲线超哥 · ETF 日线验证</title>
<style>
*{{box-sizing:border-box}}body{{background:#f3f6f5;color:#142f36;margin:0 auto;max-width:1120px;padding:28px 4%;font:16px/1.7 system-ui,sans-serif}}
a,summary{{color:#08675d}}a{{text-underline-offset:4px}}nav{{display:flex;gap:20px;flex-wrap:wrap}}
h1{{font-size:clamp(25px,4vw,37px);line-height:1.3;margin:28px 0 12px}}h2{{font-size:22px}}h3{{font-size:16px;margin:20px 0 6px}}
header{{border-left:5px solid #0b796b;padding:12px 20px;background:#dfefea}}header b,summary{{font-size:19px}}
details{{background:white;border:1px solid #d5e0df;border-radius:12px;padding:16px;margin:14px 0}}summary{{cursor:pointer;font-weight:bold}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}}
th,td{{padding:9px;text-align:right;border-bottom:1px solid #dee7e6}}th{{background:#edf5f3}}td:first-child,th:first-child{{text-align:left;position:sticky;left:0;background:#f3f7f7}}
tr:hover{{background:#eff8f6}}small{{color:#435f67}}code{{overflow-wrap:anywhere}}
</style><nav><a href="index.html">← 量化系统</a><a href="../artifacts/quxian/accounts.csv">账户结果 CSV</a>
<a href="../artifacts/quxian/daily.csv">逐日账本 CSV</a><a href="../../quxian_study/研究看板.html">视频依据</a></nav>
<h1>曲线超哥 · 沪深 300 ETF 择时验证</h1>
<p>历史开发诊断　/　510300　/　100 万元起步　/　24 个月期末至少 200 万元且每日收盘最大回撤不超过 25%</p>
<header><b>{headline}</b><br>标准费用下，分档版有 {base[0]["beat_light"]} 个窗口跑赢两成持有，严格确认版有 {base[1]["beat_light"]} 个。两成持有只限定初始投入，实际平均仓位见下表。</header>
<p>科创 50 缓存始于 2021 年，截止 2024 年底共有 969 个交易日。25 个窗口互有重叠，其中只有 2021–22 和 2023–24 两段互不重叠。原二期覆盖 73 个窗口，本页单列，未参与原股票策略排名。</p>
{"".join(panels)}
<details><summary>逐月核对 · 标准费用下的累计收益 / 最大回撤</summary><p>★ 标明两段不重叠的固定窗口。每行独立起算，末日按收盘权益结算。</p>{monthly}</details>
<h2>如何复核</h2>
<p>两版共用原研究脚本。恐慌时小仓试探，分档版允许四指数止跌或放量上涨单项确认，严格版要求同时确认。退出依据包括破低与均线走弱。每个账户空仓启动，保留可观测的历史指标，重新计算仓位状态。首个窗口没有 2020 年末的四指数信号，首日空仓。</p>
<p>仓位档位变化时按前收盘权益与价格冻结整手数量，次日开盘撮合，未成交数量下日重试，档位变化时替换。两组被动对照按系统周信号首次建仓 20% 或 98%，之后只将到账分红按周再投入。闲置现金收益为零。信号使用复权序列，账本使用未复权成交价并单计分红，除息日确认应收，支付日收盘到账。</p>
<p>沿用系统佣金万三、最低 5 元及单边滑点万五，双倍情景同时加倍。单只 ETF 每天最多一笔，买入均由开盘前现金覆盖，预留现金情景直接复用标准账本。逐日文件仅列连续账户的两种不同成本。金额以分计，price_mills 为千分之一元。</p>
<p>本页只检验视频中能写成日线规则的部分，未模拟主观选股和盘中交易。历史数据已用于研究，无法据此推断博主实盘收益或未来表现。</p>
<small>在 ashare_quant 目录运行 <code>.venv/bin/python -s quant.py quxian verify</code>，从本地缓存逐项复算。</small></html>"""


def outputs():
    records, ledgers, hashes = run()
    stats = summarize(records)
    files = [
        PLAN,
        ROOT / "experiment.json",
        ROOT / "etf_experiment.json",
        ROOT / "etf.py",
        ROOT / "etf_data.py",
        ROOT / "growth/goals.py",
        ROOT / "quxian.py",
    ]
    code = {str(p.relative_to(ROOT)): sha(p) for p in files}
    code["../quxian_study/study.py"] = sha(STUDY / "study.py")
    summary = {
        "inputs": hashes,
        "code": code,
        "results": stats,
        "scope": "2021–2024 development only",
    }
    return {
        FOLDER / "accounts.csv": pd.DataFrame(records).to_csv(index=False),
        FOLDER / "daily.csv": ledgers.to_csv(index=False),
        REPORT: render(stats, records),
        FOLDER / "summary.json": json.dumps(
            summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    args = parser.parse_args()
    for path, content in outputs().items():
        if args.action == "run":
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(content, encoding="utf-8")
        checked(path.read_bytes() == content.encode(), f"result differs {path}")
    print(args.action, REPORT)


if __name__ == "__main__":
    main()
