"""Expose the exchange extension as an explicitly separate study in the same local view."""

import json

import numpy as np
import pandas as pd

from flow.continuity import FIELDS, continuity
from flow.history import DEST, review_history
from flow.history_source import MANIFEST
from flow.history_stats import SIGNALS, TESTS
from flow.monthly import monthly
from growth.design import load
from ingest import sha
from reconcile import checked


def _records(frame):
    return json.loads(
        frame.to_json(orient="records", force_ascii=False, double_precision=14)
    )


def aggregate_audit(meta):
    rows = []
    for day, info in sorted(meta["days"].items()):
        sh, sz = info["sh"], info["sz"]
        rows.append(
            {
                "日期": day,
                "沪市证券数": sh["securities"],
                "沪市股票数": sh["equities"],
                "沪市全证券融资买入_元": sh["buy_all"],
                "沪市全证券余额_元": sh["balance_all"],
                "沪市全证券偿还_元": sh["repay_all"],
                "沪市全证券余额日核对差_元": sh["residual"],
                "沪市超100元差异的股票数": sh["alert_count"],
                "沪市余额标记": sh["balance_alert"],
                "深市证券数": sz["securities"],
                "深市股票数": sz["equities"],
                "深市全证券融资买入_元": sz["buy_all"],
                "深市明细余额合计_元": sz["balance_detail"],
            }
        )
    return pd.DataFrame(rows)


def attach(data, csvs, h, meta, days):
    obs = h["predictions"]
    stocks = (
        obs.loc[obs["sample"].eq("snapshot")]
        .set_index("code")
        .reindex(csvs["stocks"]["代码"])
    )
    checked(
        stocks.index.tolist() == [r["code"] for r in data["stocks"]]
        and stocks.signal.eq(data["coverage"]["signal"]).all()
        and stocks.credit_last.eq(data["coverage"]["last"]).all()
        and stocks.execute.eq("").all()
        and stocks.active.all(),
        "融资扩展末周名单不一致",
    )
    stocks["funded_rank"] = stocks.funded.rank(method="min", ascending=False).astype(
        int
    )
    repeat = continuity(obs).reindex(stocks.index)
    checked(
        repeat.prior_signal.notna().all()
        and repeat.prior_signal.lt(data["coverage"]["first"]).all()
        and repeat.run_weeks.fillna(0).gt(0).eq(stocks.confirmed_ratio).all(),
        "两期核对不能与本期使用重复交易日",
    )
    stocks = stocks.join(repeat)
    subset = stocks[stocks.confirmed_ratio]
    data["coverage"]["comparison"] = {
        "day": repeat.prior_signal.iloc[0],
        "known": int(subset.prior_result.ne("资料不足").sum()),
        "matched": int(subset.prior_result.eq("符合").sum()),
        "more_than_one": int(subset.run_weeks.ge(2).sum()),
        "best_funded": int(subset.funded_rank.min()) if len(subset) else None,
        "top_funded": int(subset.funded_rank.le(20).sum()),
    }
    cols = [
        "funded_score",
        "funded_rank",
        "share_shift",
        "funded",
        "delta_share",
        "delta_shift",
        "delta_blocks",
        "fit_day",
        *FIELDS,
    ]
    for left, right in zip(
        data["stocks"],
        _records(
            stocks[
                cols
                + [
                    "buy_share",
                    "financing",
                    "balance_state",
                    "sensitivity",
                    "confirmed_ratio",
                    "label",
                ]
            ]
        ),
        strict=True,
    ):
        checked(
            all(
                left[k] == right[k]
                for k in (
                    "buy_share",
                    "financing",
                    "balance_state",
                    "sensitivity",
                    "label",
                )
            )
            and left["both"] == right["confirmed_ratio"],
            "最新观察和原始 25 日核对有差异",
        )
        left.update({k: right[k] for k in cols})
    for k, c in zip(
        cols,
        [
            "融资修正后排名分",
            "融资修正后名次",
            "近5日较前15日融资占比变化",
            "融资修正后原始值",
            "买入占比对原始值调整",
            "占比变化对原始值调整",
            "偏高段数对原始值调整",
            "融资修正拟合日",
            *FIELDS.values(),
        ],
        strict=True,
    ):
        csvs["stocks"][c] = stocks[k].to_numpy()
    audit = aggregate_audit(meta)
    coefficients = []
    for r in h["coefficients"]:
        coefficients.append(
            {
                "拟合日": r["day"],
                "已启用": r["active"],
                "已到期周": r["training_weeks"],
                "训练记录": r["training_rows"],
                "最新目标可见日": days[r["last_target"]]
                if r["last_target"] is not None
                else "",
                **dict(zip(SIGNALS.values(), r["weights"], strict=True)),
            }
        )
    order = [
        "signal",
        "code",
        "execute",
        "industry",
        "sample",
        "label",
        "credit_first",
        "credit_last",
        "credit_median",
        "financing",
        "sensitivity",
        "previous_financing",
        "previous_credit_last",
        "aligned",
        "confirmed_ratio",
        "missing_fin_days",
        "missing_price_days",
        "margin_buy",
        "margin_value",
        "buy_share",
        "share1",
        "share2",
        "share3",
        "share4",
        "share_shift",
        "high_blocks",
        "alert_days",
        "balance_alert",
        "balance_state",
        "balance_delta",
        "price",
        "combined",
        "score",
        "fit_day",
        "active",
        "delta_share",
        "delta_shift",
        "delta_blocks",
        "funded",
        "funded_score",
    ]
    asc = obs[order].copy()
    asc.columns = [
        "周信号",
        "股票代码",
        "尝试执行",
        "行业",
        "时期",
        "量价方向",
        "融资起始",
        "融资截止",
        "同期融资占比中位数",
        "融资占比方向",
        "剔除异常日方向",
        "再滞后一天方向",
        "再滞后一天截止",
        "这两项均偏强",
        "去异常日仍满足",
        "缺融资明细日数",
        "无有效成交额日数",
        "融资买入额_元",
        "同期成交额_元",
        "融资买入占比",
        "第1段占比",
        "第2段占比",
        "第3段占比",
        "第4段占比",
        "近5日减前15日占比",
        "高于中位数段数",
        "异常日数",
        "沪市余额异常",
        "余额方向",
        "余额变化_元",
        "原价量预测",
        "综合预测",
        "综合排名分",
        "融资调整拟合日",
        "调整已激活",
        "占比调整",
        "变化调整",
        "段数调整",
        "融资调整后预测",
        "融资调整后排名分",
    ]
    roles = {-1: "持续偏低", 0: "方向不一", 1: "持续偏高", 2: "资料不全"}
    for k in ["融资占比方向", "剔除异常日方向", "再滞后一天方向"]:
        asc[k] = asc[k].map(roles)
    asc["量价方向"] = asc["量价方向"].map(
        {-1: "持续偏弱", 0: "方向不一", 1: "持续偏强", 2: "资料不全"}
    )
    asc["余额方向"] = asc["余额方向"].map(
        {-1: "持续减少", 0: "方向不一", 1: "持续增加", 2: "无法判断"}
    )
    asc["时期"] = asc["时期"].map({"recent": "历史周", "snapshot": "末周观察"})
    weekly = h["weekly"]
    accounts = h["accounts"]
    fields = [k for k in accounts[0] if k not in ("top", "bottom", "reasons", "yearly")]
    plain = pd.DataFrame([{k: r[k] for k in fields} for r in accounts])
    flat = []
    for r in accounts:
        for reason, count in r["reasons"].items():
            flat.append(
                {
                    **{k: r[k] for k in ("model", "pool", "mode", "name")},
                    "reason": reason,
                    "orders": count,
                }
            )
    navs = h["nav"]
    vals = {}
    for model, pool, mode in [(r["model"], r["pool"], r["mode"]) for r in accounts]:
        nav = navs[(navs.model == model) & (navs.pool == pool) & (navs["mode"] == mode)]
        series = data["accounts"]["recent"]
        checked(nav.date.tolist() == series["dates"][1:], "融资对照和基准日期不同")
        curve = [100_000_000, *nav.equity.tolist()]
        vals.setdefault(model, {}).setdefault(pool, {})[mode] = curve
        if pool == "full":
            np.testing.assert_array_equal(curve, series[model][mode]["equity"])
    raw = h["note"]["source"]
    flagged = audit.loc[audit["沪市余额标记"]]
    source = {
        "first": meta["first"],
        "last": meta["as_of"],
        "rows": raw["rows"],
        "files": raw["files"],
        "sessions": raw["sessions"],
        "alerts": len(raw["balance_alert_days"]),
        "flags": _records(flagged),
        "direct": int(audit["沪市超100元差异的股票数"].gt(0).sum()),
    }
    tracks = {}
    for code, group in obs[obs.code.isin(stocks.index)].groupby("code"):
        x = group.tail(13)
        tracks[code] = _records(
            x[
                [
                    "signal",
                    "credit_last",
                    "buy_share",
                    "credit_median",
                    "score",
                    "funded_score",
                    "financing",
                    "label",
                    "balance_state",
                ]
            ]
        )
    month_pairs, month_table = monthly(
        data["accounts"]["recent"]["dates"], vals, accounts
    )
    data["exchange"] = {
        "monthly": month_pairs,
        "summary": source,
        "source_id": meta["schema"],
        "details": h["effects"],
        "periods": _records(weekly),
        "tests": TESTS,
        "signals": SIGNALS,
        "accounts": accounts,
        "equity": vals,
        "coefficients": coefficients,
        "fits": h["note"]["model_fits"],
        "account_days": h["note"]["account_days"],
        "orders": h["note"]["orders"],
        "extra_accounts": h["note"]["added_accounts"],
        "tracks": tracks,
    }
    csvs.update(
        exchange_source=audit,
        exchange_stocks=asc,
        exchange_weekly=weekly,
        exchange_accounts=plain,
        exchange_rejected=pd.DataFrame(flat),
        exchange_nav=navs,
        exchange_monthly=month_table,
        exchange_coefficients=pd.DataFrame(coefficients),
    )


def enrich(data, csvs, days):
    h = review_history()
    meta = load(MANIFEST)
    checked(meta["summary"] == h["note"]["source"], "历史行情及融资核对表不符")
    attach(data, csvs, h, meta, days)
    data["exchange"]["receipt"] = sha(DEST / "complete.json")


def markdown(data):
    h = data["exchange"]
    a = h["summary"]
    s = h["details"]
    c = s["coverage"]
    parts = [
        "",
        "## 融资买入历史扩展",
        "",
        "[单独看融资检验](flow.html#exchange) · [个股按周观察](flow_exchange_stocks.csv) · [来源核对](flow_exchange_source.csv) · [连续账户](flow_exchange_accounts.csv) · [系数](flow_exchange_coefficients.csv)",
        "",
        f"原 25 日观察完成后，另存 {a['first']} 至 {a['last']} 的 {a['sessions']} 个交易日明细，逐日复核 {a['files']:,} 份原件、{a['rows']:,} 条股票记录。计算 2025 年以来 {c['weeks']} 个信号周的 {c['available']:,} 条股票记录，可比较的有 {c['complete']:,} 条。{c['valid_weeks']} 周能观察后续 20 日收益。融资仅用截至前一日的资料。{a['alerts']} 个交易日的沪市余额跨日核对有标记，单独列出剔除异常日的比较。",
        "",
        "### 买入占比偏高能带来额外收益吗？",
        "",
        "| 对照 | 可比周 | 平均差额（百分点） | 约 95% 区间（百分点） | 跑赢周 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in TESTS:
        v = s["effects"][key]
        lo, hi = v["range"]
        parts.append(
            f"| {v['name']} | {v['n']} | {v['avg'] * 100:+.3f} | {lo * 100:+.3f} 至 {hi * 100:+.3f} | {v['positive']} |"
        )
    parts.extend(
        [
            "",
            "按信号日确定组别，先计算同周收益差，再对可比周等权。分组均值未扣交易费用，不能与实际账户累计收益直接比较。约 95% 区间按 13 周连续分块重抽 5,000 次，未针对全部研究尝试作校正。",
            "",
            "### 融资约束及学习权重",
            "",
            "| 近期模型与股票池 | 扣费累计 | 开收盘回撤 | 日线上界 | 双倍成本累计 | 预留现金累计 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    rows = h["accounts"]
    for r in rows:
        if r["mode"] != "standard":
            continue
        modes = {
            v["mode"]: v
            for v in rows
            if v["model"] == r["model"] and v["pool"] == r["pool"]
        }
        parts.append(
            f"| {r['name']} | {r['total']:+.2%} | {r['open_dd']:.2%} | {r['upper']:.2%} | {modes['double']['total']:+.2%} | {modes['prefunded']['total']:+.2%} |"
        )
    bases = {
        v["pool"]: v
        for v in rows
        if v["model"] == "combined" and v["mode"] == "standard"
    }
    new = bases["learned"]
    old = bases["full"]
    delta = s["change"]["ic_delta"]
    high = h["monthly"]["combined"]["standard"]
    corrected = h["monthly"]["learned"]["standard"]
    plain = h["monthly"]["price"]["standard"]
    parts.extend(
        [
            "",
            f"连续账户从 2025 年初的 100 万元起步。综合模型只选融资占比偏高的股票，和融资可比池的累计净收益相差 {100 * bases['high']['vs_complete']:+.2f} 个百分点。更换候选池会改变可保留股票、换手率和在场资金。这里无法单独识别因果影响。",
            "",
            f"另试验让模型学习融资权重。积累至少 52 个已到期周后，于 {c['first_active']} 首次启用。采用 20 日融资买入占比、最近五日相对前十五日的占比变化和高于中位数的段数，按周学习过去的预测误差。启用前两套账逐笔一致。启用后同一持仓起点的净收益从 {old['active_total']:+.2%} 变为 {new['active_total']:+.2%}。{c['mature_active']} 个可观察周的平均排名相关性变化为 {delta['avg']:+.4f}，约 95% 区间为 {delta['range'][0]:+.4f} 至 {delta['range'][1]:+.4f}。",
            "",
            "### 改善是否每个月都有？",
            "",
            f"标准成本下，综合模型加入融资筛选后，月收益率在 {high['months']} 个月中有 {high['wins']} 个月超过融资可比池，{high['losses']} 个月落后。两个模拟账户的期末金额相差 {high['delta_fen'] / 100:+,.2f} 元。按逐年实际盈亏拆分，2025 年相差 {high['by_year_fen']['2025'] / 100:+,.2f} 元，2026 年截至 12 月 11 日相差 {high['by_year_fen']['2026'] / 100:+,.2f} 元。",
            "",
            f"换成原价量模型做同一筛选，{plain['wins']}/{plain['months']} 个月跑赢，期末相差 {plain['delta_fen'] / 100:+,.2f} 元。综合模型另行学习融资权重后，仅统计权重开始生效的 {corrected['months']} 个月，有 {corrected['wins']} 个月跑赢原综合模型。最后一个月只观察到 {high['last']}。各组使用各自上月末权益计算当月收益率，逐月的金额差可以累加，收益率差不能直接相加。[逐月拆解](flow_exchange_monthly.csv)",
            "",
            "这些数据来自已观察过的历史。融资买入只反映一种交易方式，不能确认买方身份或净流入。原综合模型的 181 项输入和前九组结果完整保留。",
            "",
        ]
    )
    return "\n".join(parts)
