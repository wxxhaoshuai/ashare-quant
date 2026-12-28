"""Portable local report with plain-language evidence and auditable CSVs."""

import json
from pathlib import Path

import pandas as pd

from features import Market
from flow import HERE, OUT, PLAN, REPORT
from flow.analysis import account_view, analyze, snapshot
from flow.archive import SAMPLES
from flow.catalog import CURRENT, USE, actual_inputs, coefficients, followup
from flow.coverage import available_history, exclusions, membership_note
from flow.margin import MANIFEST
from flow.pressure import DIRECTIONS
from flow.residual import extended as rules
from growth.design import load
from growth.inputs import market
from ingest import ROOT, sha, write_json
from reconcile import checked

SCENES = {"standard": "标准成本", "double": "双倍成本", "prefunded": "预留现金"}
PERIODS = {"dev": "2017—2024", "recent": "2025 年初至 2026-12-11"}
BALANCE = {1: "余额持续增", 0: "无一致方向", -1: "余额持续减", 2: "无法判断"}
ACTIVE = {1: "持续偏高", 0: "无一致方向", -1: "持续偏低", 2: "资料不足"}
EXPORTS = OUT / "exports.json"
FACTOR = REPORT / "factor_inputs.csv"
MODEL_NAMES = {
    "technical": "基础价量",
    "pressure": "新增资金线索",
    "value": "基本面代理",
    "sector": "行业",
    "market": "市场环境",
}


def records(df):
    return json.loads(
        df.to_json(orient="records", force_ascii=False, double_precision=14)
    )


def payload(z, books, root=OUT):
    plan = rules()
    early, late = market(), Market("all")
    current, scope, margin, marks = snapshot(late, z)
    scope["excluded"] = exclusions(late, current)
    scope["membership"], change, leaving = membership_note(current)
    current["leaving"] = leaving
    scope["coverage_by_year"], fiscal = available_history(z)
    p0, p1, weekly = analyze(z)
    accounts, summary, windows, navs = account_view(books, root)
    for sample, m in zip(SAMPLES, (early, late), strict=True):
        cfg = accounts[sample]
        series = m.index["H00300"].loc[cfg["dates"]]
        checked((series > 0).all() and series.index.is_unique, "基准估值异常")
        cfg["bench"] = (
            (series / series.iloc[0] * 100000000).round().astype(int).tolist()
        )
    detail = load(MANIFEST)
    factors = pd.read_csv(FACTOR)
    checked(
        len(factors) == 180
        and factors["指标"].is_unique
        and factors["组别"].eq("组合评分").sum() == 7,
        "因子清单无效",
    )
    used = actual_inputs(root, factors, MODEL_NAMES)
    follow, ic_weeks = followup(late, z, factors)
    counts = {}
    for family, family_name in MODEL_NAMES.items():
        subset = used[used["类别"] == family_name]
        counts[family] = {
            "inputs": len(subset),
            "used": int((subset[USE] > 0).sum()),
            "latest": int((subset[CURRENT] > 0).sum()),
        }
    for arm in ("residual", "conditioned", "price"):
        current[arm + "_score"] = (current[arm].rank() - 1) / (len(current) - 1) * 100
    keys = [
        "指标",
        "组别",
        "含义",
        "平均RankIC",
        "2017至2020",
        "2021至2024",
        "剔除行业均值后",
        "低减高_百分点",
        "三种分块都不跨零",
    ]
    # Group daily rows by ticker. The first financing day only provides the initial balance.
    nested = {}
    for code, rows in margin.groupby("code"):
        nested[code] = {
            "credit": records(
                rows.iloc[1:][
                    ["date", "buy", "balance", "repay", "turnover", "residual"]
                ]
            ),
            "opening": [
                rows.iloc[0].date,
                int(rows.iloc[0].balance) if pd.notna(rows.iloc[0].balance) else None,
            ],
        }
    for code, rows in marks.groupby("code"):
        nested[code]["quotes"] = records(rows.drop(columns="code"))
    tail = z.loc[z["sample"].isin(["recent", "snapshot"]) & z.code.isin(current.code)]
    for code, rows in tail.groupby("code"):
        nested[code]["trend"] = records(rows.tail(13)[["signal", "label", "score"]])
    source = {
        k: detail[k]
        for k in (
            "summary",
            "sources",
            "first",
            "as_of",
            "detail_alert_yuan",
            "precision",
        )
    }
    scope["balance_declining"] = int(
        (current.both & current.balance_state.eq(-1)).sum()
    )
    scope["balance_mixed"] = int((current.both & current.balance_state.eq(0)).sum())
    data = {
        "version": plan["id"],
        "trading_allowed": False,
        "sample": PERIODS,
        "cost": SCENES,
        "groups": plan["groups"],
        "blocks": plan["blocks"],
        "parts": MODEL_NAMES,
        "coverage": scope,
        "scope": source,
        "stocks": records(current),
        "detail": nested,
        "pressure": p0,
        "rankings": p1,
        "accounts": accounts,
        "factors": records(factors[keys]),
        "followup": records(follow),
        "inputs": records(used),
        "usage": counts,
        "latest_used": int((used[CURRENT] > 0).sum()),
        "models": len(load(root / "fits.json")["models"]),
        "accounts_n": sum(
            g["audit"]["accounts"]
            for a in books.values()
            for b in a.values()
            for g in b.values()
        ),
        "proof": {
            "days": sum(
                g["audit"]["days"]
                for a in books.values()
                for b in a.values()
                for g in b.values()
            ),
            "orders": sum(
                g["audit"]["orders"]
                for a in books.values()
                for b in a.values()
                for g in b.values()
            ),
            "error_fen": max(
                g["audit"]["max_difference_fen"]
                for a in books.values()
                for b in a.values()
                for g in b.values()
            ),
        },
    }
    selection = current.copy()
    selection["label"] = selection.label.map(DIRECTIONS)
    selection["balance_state"] = selection.balance_state.map(BALANCE)
    for f in ("financing", "sensitivity"):
        selection[f] = selection[f].map(ACTIVE)
    u = selection[
        [
            "signal",
            "code",
            "name",
            "industry",
            "label",
            "financing",
            "sensitivity",
            "both",
            "buy_share",
            "margin_buy",
            "balance_state",
            "balance_alert",
            "balance_delta",
            "score",
            "code_rank",
            "state",
            "peer",
            "up20",
            "close20",
            "turn_20",
            "volume_ratio",
            "CORR20",
            "CORD30",
            "fin_period",
            "fin_known",
            "profit_delta",
            "revenue_growth",
            "margin_delta",
        ]
    ].copy()
    u.columns = [
        "信号日",
        "代码",
        "简称",
        "行业",
        "量价",
        "融资买入占比",
        "去异常日复算",
        "两项同时偏强且复算仍高",
        "融资买入占成交额比_小数",
        "20日融资买入_元",
        "融资余额方向",
        "余额核验异常",
        "20日余额变化_元",
        "综合相对分",
        "排名",
        "市场环境",
        "同行强度",
        "涨跌成交额差占比",
        "收盘位置",
        "20日换手_百分数",
        "5日对前15日成交额倍数",
        "20日量价相关",
        "30日量价变化相关",
        "财报期末",
        "比较材料可用日",
        "归母利润标准化变化",
        "收入同比",
        "归母利润率变化",
    ]
    u["市场环境"] = u["市场环境"].map(
        {"stress": "急跌或深回撤", "fall": "偏弱", "mixed": "震荡", "rise": "偏强"}
    )
    u.insert(2, "融资截至日", scope["last"])
    u.insert(3, "估值截至日", selection.value_date)
    u["名单变更生效日"] = scope["membership"]["effective"]
    u["调样后是否保留在指数"] = ~selection.leaving
    u["对照_原价量相对排名分"] = selection.price_score
    u["补充试验_误差修正相对排名分"] = selection.residual_score
    u["补充试验_误差修正加市场广度相对排名分"] = selection.conditioned_score
    for k, v in MODEL_NAMES.items():
        u[v + "贡献_相对当周平均原始值"] = selection["rel_part_" + k]
    for k in range(1, 5):
        u[f"量价第{k}段方向"] = selection[f"p{k}"]
        u[f"融资第{k}段买入占比"] = selection[f"share{k}"]
    csvs = {
        "stocks": u,
        "membership": change,
        "financial_coverage": fiscal,
        "quotes": marks,
        "financing": margin,
        "weekly": weekly,
        "accounts": summary,
        "windows": windows,
        "nav": navs,
        "fits": pd.DataFrame(load(root / "fits.json")["models"]),
        "corrections": coefficients(root),
        "inputs": used,
        "followup": follow,
        "followup_weeks": ic_weeks,
    }
    if (root / "exchange/complete.json").exists():
        from flow.history_report import enrich

        enrich(data, csvs, late.days)
    table = csvs["stocks"]
    focus = table.loc[table["两项同时偏强且复算仍高"]].copy()
    csvs["overlap"] = focus.sort_values(["排名", "代码"], kind="stable")
    data["coverage"]["overlap_rank"] = {
        "best": int(focus["排名"].min()) if len(focus) else None,
        "top": int(focus["排名"].le(20).sum()),
        "top_funded": int(focus["融资修正后名次"].le(20).sum())
        if "融资修正后名次" in focus
        else None,
    }
    return data, csvs


def package(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")


def render(data, csvs, dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    written = []
    for name, frame in csvs.items():
        path = dest / f"flow_{name}.csv"
        frame.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.14g")
        written.append(path)
    path = dest / "flow.json"
    packed = package(data)
    path.write_text(packed + "\n", encoding="utf-8")
    written.append(path)
    html = (HERE / "dashboard.html").read_text()
    checked(
        html.count("/*DATASET*/")
        == html.count("/*BASE_STYLES*/")
        == html.count("/*APP*/")
        == 1,
        "看板模板损坏",
    )
    html = html.replace("/*BASE_STYLES*/", (ROOT / "phase.css").read_text()).replace(
        "/*APP*/", (HERE / "app.js").read_text()
    )
    path = dest / "flow.html"
    path.write_text(html.replace("/*DATASET*/", packed), encoding="utf-8")
    written.append(path)
    path = dest / "flow.md"
    path.write_text(markdown(data), encoding="utf-8")
    written.append(path)
    return {p.name: sha(p) for p in written}


def generate(z, accounts):
    from report import dashboard

    data, csvs = payload(z, accounts)
    files = render(data, csvs, REPORT)
    write_json(
        EXPORTS,
        {
            "version": data["version"],
            "files": files,
            "factor_hash": sha(FACTOR),
            "margin_hash": sha(MANIFEST),
            "plan": sha(PLAN),
            "books": sha(OUT / "completed.json"),
            "extension": sha(OUT / "residual/complete.json"),
            "exchange": data.get("exchange", {}).get("receipt"),
        },
    )
    dashboard()
    print(REPORT / "flow.html")


def status(z, accounts, code=None):
    if code:
        latest, info, _, _ = snapshot(Market("all"), z)
        options = latest.loc[latest.code.str[-6:].eq(code) | latest.code.eq(code)]
        if len(options) != 1:
            raise ValueError("此证券不在当周完整观察范围，请输入六位代码")
        r = options.iloc[0]
        note, _, leaving = membership_note(latest)
        if leaving.loc[r.name]:
            print(note["effective"], "已调出沪深 300，仅展示调样前的研究分数")
        print(
            r.signal,
            r["name"],
            r.code,
            "量价",
            DIRECTIONS[int(r.label)],
            "融资截至",
            info["last"],
            ACTIVE[int(r.financing)],
        )
        print(
            "融资买入占比",
            f"{r.buy_share:.2%}",
            BALANCE[int(r.balance_state)],
            "模型相对排名分",
            round(r.score, 2),
        )
        if r.balance_alert:
            print("跨日余额未通过核验，暂停判断余额趋势")
        print("五类贡献相对当周平均原始预测，非收益率")
        for k, v in MODEL_NAMES.items():
            print(v, f"{r['rel_part_' + k]:+.6f}")
    else:
        for s in SAMPLES:
            print(PERIODS[s], "标准成本")
            for arm, name in rules()["groups"].items():
                q = accounts[s][arm]["standard"]
                r = q["full"]
                print(
                    name,
                    f"累计 {r['total']:+.2%} · 开收盘回撤 {r['risk']['drawdown']:.2%} · 日线上界 {r['risk']['upper']:.2%}",
                    f"· 两年达标 {sum(t['qualified'] for t in q['trials'])}/{len(q['trials'])}"
                    if q["trials"]
                    else "",
                )
    if (OUT / "exchange/complete.json").is_file():
        from flow.history import review_history

        extra = review_history()
        if code:
            latest = extra["predictions"].query("sample == 'snapshot'")
            matched = latest.loc[
                latest.code.str[-6:].eq(code) | latest.code.eq(code)
            ].iloc[0]
            print(
                "交易所融资调整后排名分", round(matched.funded_score, 2), "仅补充研究"
            )
        else:
            print("交易所融资补充 · 标准成本 · 2025 年初至 2026-12-11")
            for item in extra["accounts"]:
                if item["mode"] == "standard":
                    print(
                        item["name"],
                        f"累计 {item['total']:+.2%} · 开收盘回撤 {item['open_dd']:.2%}",
                    )
    print("历史研究，融资买入只覆盖融资交易，不连接券商。")


def markdown(data):
    """Build the reader copy from the same account snapshots as the local UI."""
    c = data["coverage"]
    roster = c["membership"]
    parts = data["usage"]
    p0 = data["pressure"]
    acc = data["accounts"]
    names = data["groups"]
    late = acc["recent"]
    dev = acc["dev"]
    combined = late["combined"]["standard"]
    price = late["price"]["standard"]
    correction = late["residual"]["standard"]
    biggest = correction["pnl"]["top"][0]
    income = combined["pnl"]
    active = data["latest_used"]
    lines = [
        "# 沪深 300 资金观察与多因子选股",
        "",
        "[交互看板](flow.html) · [个股证据及评分](flow_stocks.csv) · [完整方法与复现](../FLOW.md) · [旧模型因子复查](factor_review.md)",
        "",
        f"截至 **{c['signal']} 收盘**，{c['count']} 只合格股票中有 **{c['aligned']} 只** 同时出现量价偏强和融资买入占比较高。现有证据无法确认这批股票存在持续净买入。新综合模型近期扣费后累计 **{combined['total']:+.2%}**，原价量对照为 **{price['total']:+.2%}**。保留研究功能，不据此更换交易规则。",
        "",
        "## P0　有没有持续买入的线索？",
        "",
        f"**名单日期**　按 {c['signal']} 的成分评分。{roster['effective']} 指数调入 {roster['in']} 只、调出 {roster['out']} 只。上周同时满足两项条件的股票中调出 {roster['overlap']} 只，原综合前 20 名调出 {roster['top20']} 只。新调入股票未补打旧分。[调样清单](flow_membership.csv)",
        "",
        "当周沪深 300 成分股未全部入选。"
        + "。".join(r["name"] + r["reasons"] for r in c["excluded"])
        + "。",
        "",
        f"1. 从 {c['price_dates'][0][0]} 到 {c['signal']}，把 20 个交易日分成四段。看收盘靠近高点还是低点，再看上涨和下跌时哪边成交额更大。至少三段偏强、末段和全期同样偏强的有 **{c['strong']} 只**。",
        f"2. 融资只使用信号日前一天及更早的资料。{c['first']} 至 {c['last']} 的融资买入额占成交额的中位数为 {c['median']:.2%}。按相同的四段规则，持续高于同期中位数的有 **{c['high']} 只**。剔除 {'、'.join(c['alerts'])} 后复算，两组的交集仍为 **{c['aligned']} 只**。",
        f"3. 两项同时满足的股票中，{c['unconfirmed']} 只余额核对有差异，{c['balance_declining']} 只余额持续下降，{c['balance_mixed']} 只方向不一，{c['higher']} 只符合余额持续增加。融资买入可以伴随偿还，成交额也无法识别买方身份。",
        "",
        "| 股票 | 代码 | 20 日融资买入占比 | 四段高于中位数 | 融资余额 | 综合名次 |",
        "|---|---|---:|---:|---|---:|",
    ]
    for r in sorted(
        [s for s in data["stocks"] if s["both"]], key=lambda s: -s["buy_share"]
    ):
        verdict = "核对有差异" if r["balance_alert"] else BALANCE[r["balance_state"]]
        lines.append(
            f"| {r['name']} | {r['code']} | {r['buy_share']:.2%} | {int(r['high_blocks'])}/4 | {verdict} | {r['code_rank']} |"
        )
    more = ""
    if "comparison" in c:
        t = c["comparison"]
        more = (
            f"融资修正后最高为第 {t['best_funded']} 名，进入前 20 的有 {t['top_funded']} 只。"
            f"其中 {t['more_than_one']} 只在上一周也同时满足两项条件。相邻周共享多天行情。"
            f"另找两项指标与本期都没有重复交易日的最近信号周（{t['day']}），"
            f"这 {c['aligned']} 只中有 {t['known']} 只可核对，有 {t['matched']} 只在两期均满足条件。"
            "这项事后对照只描述重复出现的情况，不进入评分。"
        )
    lines.extend(
        [
            "",
            f"[这 {c['aligned']} 只的完整证据表](flow_overlap.csv)中，原综合分排名最高为第 {c['overlap_rank']['best']} 名，进入当周前 20 的有 {c['overlap_rank']['top']} 只。{more}这里只比较评分，实际模拟账户还须按行业上限和持仓保留规则调整。",
            "",
            f"表中按融资买入占比降序列出。{c['affected']} 只沪市股票的融资余额、买入和偿还记录无法按日核平，暂停判断这些股票的余额方向。深市原表缺少直接偿还字段，按原表余额观察。见[上交所融资融券交易明细](https://www.sse.com.cn/market/othersdata/margin/detail/)、[深交所融资融券交易公开信息](https://www.szse.cn/disclosure/margin/margin/index.html)及[本地逐日核对表](flow_financing.csv)。",
            "",
            "### 如果只看量价，之后能跑赢吗？",
            "",
            "首轮融资原件覆盖 25 个交易日。下表只检查日线量价偏强组，将下一交易日开盘到第 21 个交易日开盘的调整价格涨跌，与同周有有效回报的股票池均值比较。每周等权，未扣费。",
            "",
            "| 时期 | 跑赢周 / 可比周 | 组均值 | 同周股票池 | 差额（百分点） | 约 95% 区间（百分点） |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for period, title in PERIODS.items():
        g = p0[period]["strong"]
        lines.append(
            f"| {title} | {g['positive']}/{g['n']} | {g['raw']:+.3%} | {g['pool']:+.3%} | {100 * g['avg']:+.3f} | {100 * g['range'][0]:+.3f} 至 {100 * g['range'][1]:+.3f} |"
        )
    lines.extend(
        [
            "",
            "两段区间都跨过零。近期均值偏高，仍可能由少数相邻周推动。区间按连续 13 周循环分块重抽 5,000 次估算，未对全部研究尝试作校正。",
            "",
            "## P1　AI 综合分怎么来？",
            "",
            f"按当周股票重新排名，最高为 100 分，最低为 0 分。分数不能解释为上涨概率。LightGBM 每四个信号周重新训练，用最多 208 个已有结果的历史周。最新一次拟合在 181 项中实际使用了 {active} 项。看板可以查看每只股票的五类贡献及最近 13 周相对分数。",
            "",
            "| 输入组 | 提供 | 128 次中曾用 | 最新拟合使用 |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, name in MODEL_NAMES.items():
        s = parts[key]
        lines.append(f"| {name} | {s['inputs']} | {s['used']} | {s['latest']} |")
    lines.extend(
        [
            "",
            f"旧模型的 173 项与本期 181 项都包含 158 项基础价量输入。基本面使用滞后 20 个交易日的估值和盈利代理，可能受数据商后续修订影响。最新 {c['yoy']} 只股票的财报同比单独展示。交易所融资买入单独做补充试验。大模型公告评级没有参与本轮训练。",
            "",
            "旧模型的 8 条线索来自低换手、价格与成交量低相关、涨跌和成交量变化低相关三个方向。用近期 96 个完整观察周检查，与新增个股输入合计 24 项，逐周计算秩相关。8 项仍为负，24 项中没有一项的近似同时区间在 8、13、26 周三种分块下都排除零。这属于事后检验。[输入清单](flow_inputs.csv) · [跨期对比](flow_followup.csv) · [逐周数据](flow_followup_weeks.csv)",
            "",
            "## 真实约束下的模拟账户",
            "",
            "每段各从 100 万元开始，目标持股 20 只。所有组都使用同样的行业上限、风险调仓、税费滑点及成交限制。下表采用标准成本。两年达标要求期末权益至少 200 万元，同时从历史高点到低点的开收盘最大回撤不超过 25%。",
            "",
            "| 模型 | 2017—24 年化 | 两年达标 | 近期累计 | 近期开收盘回撤 | 近期日线回撤上界 | 双倍成本近期累计 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, title in names.items():
        early = dev[k]["standard"]
        r = late[k]["standard"]
        marker = "（追加）" if k in ("residual", "conditioned") else ""
        lines.append(
            f"| {title}{marker} | {early['cagr']:+.2%} | {early['hits']}/{early['n']} | {r['total']:+.2%} | {r['open_dd']:.2%} | {r['upper']:.2%} | {late[k]['double']['total']:+.2%} |"
        )
    lines.extend(
        [
            "",
            f"- **翻倍目标尚未通过。** 开发期有 73 个重叠起点。原价量组命中的 {dev['price']['standard']['hits']} 个窗口最多只有 {dev['price']['standard']['disjoint']} 个互不重叠。综合组的两年净收益中位数为 {dev['combined']['standard']['median']:+.2%}。近期为 {combined['first']} 至 {combined['last']}，不足两年。沪深 300 全收益同期为 {late['bench'][-1] / 1e8 - 1:+.2%}，用作满仓参考。",
            f"- **新增指标未带来稳定改善。** 综合组近期比去掉新增资金项低 {(late['no_flow']['standard']['total'] - combined['total']) * 100:.2f} 个百分点，比原价量组低 {(price['total'] - combined['total']) * 100:.2f} 个百分点。删掉一组输入后会重新训练，持仓和交易路径也会变化。",
            f"- **亏损来自哪里？** 综合模型近期价格损益 {income['price_fen'] / 100:+,.2f} 元，净分红 {income['dividend_fen'] / 100:+,.2f} 元，费用及滑点 {income['cost_fen'] / 100:,.2f} 元，合计 {income['net_fen'] / 100:+,.2f} 元。按原成交加回全部费用后，仍为 {(income['price_fen'] + income['dividend_fen']) / 100:+,.2f} 元。",
            f"- **补充试验仍受个股影响。** 查看首轮七组后追加两组误差修正。普通修正组近期净收益 {correction['net_fen'] / 100:,.2f} 元，其中 {biggest['code']} 贡献 {biggest['net_fen'] / 100:,.2f} 元，占 {biggest['net_fen'] / correction['net_fen']:.2%}。这只是原账本的损益拆分。双倍成本下该组累计 {late['residual']['double']['total']:+.2%}。",
            "",
            f"核对了 {data['models']:,} 次树模型拟合、{data['accounts_n']:,} 个账户、{data['proof']['days']:,} 个账户日和 {data['proof']['orders']:,} 笔模拟委托，最大账差 {data['proof']['error_fen']} 分。各组使用同一批已观察历史，不能将账户数量当成独立样本量。尚未连接实盘。",
            "",
            "[全部连续账户](flow_accounts.csv) · [逐日权益](flow_nav.csv) · [两年窗口](flow_windows.csv) · [分周统计](flow_weekly.csv) · [训练日期](flow_fits.csv) · [修正系数](flow_corrections.csv)",
            "",
        ]
    )
    if "exchange" in data:
        from flow.history_report import markdown as extra_section

        lines.insert(
            6, "融资历史补充及其对账户的影响见文末和[融资检验](flow.html#exchange)。"
        )
        lines.insert(7, "")
        lines.append(extra_section(data))
    return "\n".join(lines)
