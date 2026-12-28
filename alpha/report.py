"""Static, locally verifiable evidence. No external scripts, prices or screenshots."""

from collections import Counter

import pandas as pd

from alpha import (
    HERE,
    OUT,
    PLAN,
    REPORT,
    blend,
    credit_review,
    design,
    endpoint,
    exit_risk,
    extra_watch,
    ledger_check,
    minute_review,
    periods,
    persistence,
    run,
    shadow,
    storage,
    training,
)
from alpha.common import encode, guard, read, sha, write

EXPORTS = OUT / "exports.json"
PAGE = REPORT / "alpha.html"
CPU = OUT / "mac_cpu.json"
TREES = OUT / "mac_lightgbm.json"
SAMPLES = {
    "train": "训练期",
    "validation": "验证期",
    "recent": "近期复核",
    "snapshot": "末周观察",
}
MODES = {"standard": "标准成本", "double": "双倍成本", "prefunded": "预留现金"}
ARM_KEYS = list(blend.ARMS)
BLOCKS = [8, 13, 26]
WHY = {
    "coverage": "有效周不足",
    "uncertain": "联合区间未全为正",
    "spread": "前后组差未为正",
}
OPS = {"random": "随机", "crossover": "交叉", "mutation": "变异"}
DROPS = {"same_rank": "相同或反向排名", "correlated": "相似度过高"}
TRIAL_FIELDS = [
    "id",
    "generation",
    "operation",
    "formula",
    "direction",
    "ic",
    "score",
    "nodes",
    "weeks",
    "coverage",
    "reason",
    "fold_ic",
    "parents",
    "duplicate_of",
]


def percent(x):
    return "—" if x is None else f"{x:+.2%}".replace("-", "−")


def percent_plain(x):
    return "—" if x is None else f"{x:.2%}"


def drawdown(row, upper=False):
    text = percent_plain(row["upper" if upper else "open_dd"])
    if text == "25.00%":
        return text + (
            "（合格）"
            if row["upper_within" if upper else "open_within"]
            else "（超限）"
        )
    return text


def number(x):
    return "—" if x is None else f"{x:+.4f}".replace("-", "−")


def factor_reason(key, verdict):
    if key == "turn_20":
        return "用于控制换手，调整后自身没有可比较变化"
    if verdict["pass"]:
        return "通过历史筛查"
    return "、".join(dict.fromkeys(WHY[reason] for _, reason in verdict["issues"]))


def cpu_proof():
    if not CPU.exists():
        return None
    c = read(CPU)
    expected = read(training.RECORD)
    guard(
        c["receipt"] == sha(training.RECORD)
        and all(s["digest"] == expected["digest"] for s in c["searches"])
        and c["torch_cpu"]["training_sha256"]
        == read(training.SEARCH)["train"]["sha256"],
        "本机复核归档不匹配",
    )
    return c


def tree_proof():
    if not TREES.exists():
        return None
    from alpha import OLD, safeguard
    from forward import scores

    log = read(TREES)
    expected = scores._models(safeguard.SIGNAL)
    guard(
        log["tool"] == sha(HERE / "refit.py") and len(log["runs"]) == 3,
        "复训记录与代码不符",
    )
    for row in log["runs"]:
        guard(
            row["fits_sha256"] == sha(OLD / "fits.json")
            and row["key"] == safeguard.KEY
            and row["fit"] == scores.FIT
            and row["signal"] == safeguard.SIGNAL
            and row["read_only"]
            and set(row["models"]) == set(expected),
            "复训版本不符",
        )
        for arm, m in row["models"].items():
            item = expected[arm]
            guard(
                all(m[k] == item[k] for k in ("model", "sha256", "last_label", "n"))
                and m["inputs"] == item["width"]
                and m["fit_prediction"] == {"max_error": 0, "rows": item["predictions"]}
                and m["observation"] == {"max_error": 0, "rows": 300},
                "模型或评分复训复核失败",
            )
    return log


def _record(prices, catalog):
    cols = [
        "code",
        "name",
        "industry",
        "pressure",
        "participation",
        "_credit_alert",
        "_strict",
        *sorted(catalog),
    ]
    cols.extend(k + arm for k in ("rank_", "member_") for arm in ARM_KEYS)
    view = prices[cols].sort_values("code")
    return view.astype(object).where(view.notna(), None).to_dict("records")


def payload(summary, ledger, search, stamp, *, observation=None, stocks=None):
    cfg = read(PLAN)
    selection = {r["trial"]: r["id"] for r in search["selected"]}
    trials = [
        {**{k: row[k] for k in TRIAL_FIELDS}, "retained": selection.get(row["id"])}
        for row in search["trials"]
    ]
    use = Counter(
        leaf
        for row in search["selected"]
        for leaf in search["features"]
        if leaf in _leaves(row["tree"])
    )
    mining = {
        k: v
        for k, v in search.items()
        if k
        in (
            "attempts",
            "operations",
            "rules",
            "train",
            "selected",
            "generations",
            "selection_sha256",
        )
    }
    mining.update(
        trials=trials,
        occurrences=use,
        duplicates=sum(t["reason"] == "same_rank" for t in trials),
        repeated=sum(t["reason"] == "correlated" for t in trials),
        cross=read(training.CROSSCHECK),
    )
    if observation is not None:
        guard(
            stocks is not None and len(stocks) == 300 and not observation["trade"],
            "观察档案不完整",
        )
        watch = {"info": observation, "stocks": _record(stocks, summary["catalog"])}
    else:
        watch = None
    proof = design.lock()
    return {
        "r": summary,
        "book": {k: ledger[k] for k in ("accounts", "windows", "nav")},
        "search": mining,
        "cfg": cfg,
        "stamp": stamp,
        "order": ARM_KEYS,
        "samples": SAMPLES,
        "modes": MODES,
        "kinds": proof["spec"]["kinds"],
        "locked": proof["locked"],
        "clock": endpoint.rationale(),
        "paper": watch,
        "cpu": cpu_proof(),
        "trees": tree_proof(),
    }


def _leaves(tree):
    if isinstance(tree, str):
        return {tree}
    return set().union(*(_leaves(child) for child in tree[1:]))


def page(data):
    safe = (
        encode(data)
        .decode()
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    template = (HERE / "dashboard.html").read_text()
    guard(
        all(
            template.count(token) == 1
            for token in ("/*STYLE*/", "/*PAYLOAD*/", "/*APP*/")
        ),
        "界面模板不完整",
    )
    return (
        template.replace("/*STYLE*/", (HERE / "style.css").read_text())
        .replace("/*APP*/", (HERE / "app.js").read_text())
        .replace("/*PAYLOAD*/", safe)
    )


def factor_rows(d):
    stats = d["r"]["statistics"]
    table = {(r["epoch"], r["horizon"], r["factor"]): r for r in stats["totals"]}
    out = []
    for key, item in d["r"]["catalog"].items():
        verdict = stats["checks"][key]
        row = {
            "标识": key,
            "分组": d["kinds"][item["family"]],
            "名称": item["name"],
            "定义": item["formula"],
            "方向": "高值优先" if item["direction"] > 0 else "低值优先",
            "历史门槛": "通过" if verdict["pass"] else "未通过",
            "判定说明": factor_reason(key, verdict),
        }
        for sample in blend.SAMPLES:
            label = SAMPLES[sample]
            m = table[sample, 20, key]
            values = {
                "到期周": m["weeks"],
                "有效周": m["valid"],
                "组差周": m["spread_weeks"],
                "因子覆盖率": m["coverage"],
                "原始秩相关": m["raw"],
                "控制后秩相关": m["residual"],
                "前后组毛收益差": m["spread"],
                "前组相对全池": m["edge"],
                "5日控制后秩相关": table[sample, 5, key]["residual"],
            }
            for b in BLOCKS:
                values[f"{b}周同时下界"] = m[f"low{b}"]
                values[f"{b}周同时上界"] = m[f"high{b}"]
            row.update({label + "_" + k: v for k, v in values.items()})
        out.append(row)
    return out


def annual_csv(rows, catalog):
    return csv(
        [
            {
                "时期": SAMPLES[v["sample"]],
                "标识": v["key"],
                "组合": blend.ARMS[v["key"]]
                if v["key"] in blend.ARMS
                else "单独加入" + catalog[v["key"]]["name"],
                "费用假设": MODES[v["mode"]],
                "年份": v["year"],
                "首日": v["first"],
                "末日": v["last"],
                "期初权益元": v["start_fen"] / 100,
                "期末权益元": v["end_fen"] / 100,
                "年度净收益率": v["total"],
                "同期原价量净收益率": v["price"],
                "相对原价量收益率差": v["difference"],
                "股价贡献元": v["price_fen"] / 100,
                "净分红元": v["dividend_fen"] / 100,
                "费用元": v["cost_fen"] / 100,
                "净盈亏元": v["net_fen"] / 100,
            }
            for v in rows
        ]
    )


def solo_csv(frame, catalog):
    return csv(
        frame.assign(
            名称=frame.factor.map({k: v["name"] for k, v in catalog.items()})
        ).rename(
            columns={
                "signal": "信号日",
                "code": "证券",
                "factor": "因子",
                "used": "本股使用单项信息",
                "rank_price": "原价量名次",
                "member_price": "原价量观察入组",
                "score": "单项混合排名分",
                "rank_single": "单项混合名次",
                "member_single": "单项混合观察入组",
            }
        )
    )


def candidates(d):
    info = d["r"]["increments"]
    keys = [k for k, c in info["checks"].items() if c["net_gate"] and c["used"]]
    if not d.get("annual"):
        return []
    rows = [
        "执行周数统计实际排出名次的调仓周。比较账户收益时，每个自然周取最后一次估值。验证期两种口径都是 152 周。近期有 100 个执行周、101 个估值周，第一周为 2025 年 1 月 2 至 3 日，两个账户都持有现金。预留现金情形单独报告，不进入联合区间或账户筛查。",
        "",
        "年度比较沿用上年结余，只在更换历史区间时从 100 万元重启。2026 年仅到 12 月 11 日。[全部分年净收益和归因](alpha_annual.csv)",
        "",
    ]
    lookup = {(r["arm"], r["sample"], r["scenario"]): r for r in info["accounts"]}
    for k in keys:
        title = d["r"]["catalog"][k]["name"]
        check = info["checks"][k]
        rows.extend(
            [
                f"### 单项账户复核 · {title}（{k}）",
                "",
                "以下是从 41 项试验中按账户结果找到的案例。每项只占 20%，另有 80% 原价量。收益属于整个组合。两段历史均已被前期项目使用，无法证明未来能稳定盈利。",
                "",
                "| 时期 | 规则 | 组合累计净收益 | 领先百分点 | 开收盘回撤 |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for sample in blend.SAMPLES:
            for mode, mode_label in MODES.items():
                r = lookup[info["arms"][k], sample, mode]
                rows.append(
                    f"| {SAMPLES[sample]} | {mode_label} | {percent(r['total'])} | {number(r['vs_price'] * 100)} | {drawdown(r)} |"
                )
        rows.extend(
            [
                "",
                "| 按标准费用 | 单项组合 | 同期原价量 | 领先百分点 |",
                "|---|---:|---:|---:|",
            ]
        )
        for v in d["annual"]:
            if v["key"] == k and v["mode"] == "standard":
                rows.append(
                    f"| {v['year']} 至 {v['last'][5:]} | {percent(v['total'])} | {percent(v['price'])} | {number(v['difference'] * 100)} |"
                )
        rows.append("")
        for sample in blend.SAMPLES:
            v = check["periods"][sample]["scenarios"]["standard"]
            lo, hi, _ = v["intervals"]["13"]
            rows.append(
                f"{SAMPLES[sample]}标准费用下，周对数收益差均值为 {v['mean']:+.5f}。13 周分块的 95% 同时区间为 {lo:+.5f} 至 {hi:+.5f}。"
            )
            rows.append("")
        if not check["joint"]:
            rows.extend(
                [
                    "该项没有通过联合检验。账户表现不能替代对独立选股能力及不确定性的检验。未调整模拟计划。",
                    "",
                ]
            )
    return rows


def watch_lines(info):
    active = sum(v["active"] for v in info["single"].values())
    return [
        "## 41 项单独加入的观察",
        "",
        f"上海时间 {info['created'][:19].replace('T', ' ')}，在本机历史回测已完成、次周尚未开盘时，补充留档全部 41 项单项组合。{active} 项达到当周覆盖要求，未达到的单项退回原价量，不能据此判断其贡献。每份名单从空仓按同一行业上限选出 20 只，仅比较静态等权毛收益。它与按周调仓、扣费的历史账户口径不同，也不改变模拟盘。",
        "",
        "[下载 12,300 条单项排名](alpha_single_watch.csv)　[补充留档凭证](../artifacts/alpha/single_observation/complete.json)",
        "",
    ]


def incremental(d):
    supplement = d["r"]["increments"]
    names = {a: k for k, a in supplement["arms"].items()}
    rows = []
    for r in supplement["accounts"]:
        if r["arm"] == "price":
            continue
        k = names[r["arm"]]
        item = d["r"]["catalog"][k]
        check = supplement["checks"][k]
        section = check["periods"][r["sample"]]
        evidence = section["scenarios"].get(r["scenario"], {})
        base = {
            "因子": k,
            "名称": item["name"],
            "时期": SAMPLES[r["sample"]],
            "费用假设": MODES[r["scenario"]],
            "组合净收益率": r["total"],
            "年化收益率": r["cagr"],
            "相对原价量收益率差": r["vs_price"],
            "净盈亏元": r["net_fen"] / 100,
            "总费用元": r["cost_fen"] / 100,
            "相对原价量价格贡献差元": r["difference"]["price_fen"] / 100,
            "相对原价量净分红差元": r["difference"]["dividend_fen"] / 100,
            "相对原价量费用差元": r["difference"]["cost_fen"] / 100,
            "相对原价量净盈亏差元": r["difference"]["net_fen"] / 100,
            "开收盘回撤未超25%": r["open_within"],
            "日线上界未超25%": r["upper_within"],
            "开收盘回撤": r["open_dd"],
            "日线上界": r["upper"],
            "两年期达标": r["hits"],
            "完整两年窗数": r["n"],
            "启用周": section["active"],
            "总执行周": section["weeks"],
            "估值自然周": evidence.get("weeks"),
            "此行参与账户与区间筛查": bool(evidence),
            "此行盈利且领先并满足回撤要求": r["net_fen"] > 0
            and r["vs_price"] > 0
            and r["open_within"]
            and r["upper_within"],
            "使用记录占比": section["used"] / section["rows"],
            "两段因子筛查": check["evidence"],
            "两段覆盖": check["used"],
            "因子两段净收益和风控_仅标准与双倍": check["net_gate"],
            "因子两段增量区间_仅标准与双倍": check["lower_gate"],
            "因子联合证据": check["joint"],
            "周对数收益差均值": evidence.get("mean"),
        }
        for b, v in evidence.get("intervals", {}).items():
            base[b + "周同时下界"] = v[0]
            base[b + "周同时上界"] = v[1]
        rows.append(base)
    guard(len(rows) == 246, "单项收益导出缺行")
    return rows


def comparison(r, window=False):
    row = {
        "阶段": SAMPLES[r["sample"]],
        "策略": r["name"],
        "成本假设": MODES[r["scenario"]],
        "开始": r["first"],
        "截至": r["last"],
        "起始资金元": r["start_fen"] / 100,
        "期末权益元": r["end_fen"] / 100,
        "净盈亏元": r["net_fen"] / 100,
        "交易成本元": r["cost_fen"] / 100,
        **{
            k + "元": r["costs"][col] / 100
            for k, col in (
                ("佣金", "commission"),
                ("印花税", "stamp"),
                ("过户费", "transfer"),
                ("冲击成本", "impact"),
            )
        },
        "累计净收益率": r["total"],
        "年化收益率": r["cagr"],
        "相对原价量": r["vs_price"],
        "全收益指数": r["bench"],
        "相对指数": r["vs_bench"],
        "最大收盘回撤": r["drawdown"],
        "开收盘最大回撤": r["open_dd"],
        "日线回撤上界": r["upper"],
        "开收盘回撤未超25%": r["open_within"],
        "日线上界未超25%": r["upper_within"],
        "平均仓位": r["average_weight"],
        "订单数": r["orders"],
        "模拟成交数": r["fills"],
    }
    if window:
        row.update(
            {
                "两年达标": bool(r["qualified"]),
                "保守口径达标": bool(r["conservative"]),
                "期末已全现金达标": bool(r["cash_goal"]),
            }
        )
    else:
        row.update(
            {
                "两年窗口数": r["n"],
                "两年达标窗数": r["hits"],
                "最多不重叠窗口": r["disjoint_n"],
                "价格贡献元": r["pnl"]["price_fen"] / 100,
                "分红净贡献元": r["pnl"]["dividend_fen"] / 100,
            }
        )
    return row


def curves(nav):
    rows = []
    for sample in blend.SAMPLES:
        d = nav[sample]
        for mode, caption in MODES.items():
            for i, day in enumerate(d["dates"]):
                rows.append(
                    {
                        "阶段": SAMPLES[sample],
                        "日期": day,
                        "成本假设": caption,
                        "全收益指数等值元": d["bench"][i] / 100,
                        **{
                            blend.ARMS[k] + "权益元": d["arms"][k][mode][i] / 100
                            for k in ARM_KEYS
                        },
                    }
                )
    return rows


def attempts(search):
    return [
        {
            "编号": r["id"],
            "代次": r["generation"],
            "产生方式": OPS[r["operation"]],
            "父公式": " ".join(r["parents"]),
            "原表达式": r["formula"],
            "表达式节点": r["nodes"],
            "训练方向": r["direction"],
            "原方向训练秩相关": r["ic"],
            "适应度": r["score"],
            "周数": r["weeks"],
            "覆盖率": r["coverage"],
            "进入验证": r["retained"],
            "筛选备注": DROPS.get(r["reason"], r["reason"]),
            "重复对象": r["duplicate_of"],
            **{f"训练段{i}相关": x for i, x in enumerate(r["fold_ic"], 1)},
        }
        for r in search["trials"]
    ]


def _stocks(records):
    for x in records:
        yield {
            "证券": x["code"],
            "名称": x["name"],
            "行业": x["industry"],
            "原量价状态": x["pressure"],
            "原融资参与状态": x["participation"],
            "余额差异警报": x["_credit_alert"],
            "分时开高低收精确一致": x["_strict"],
            "融资买入占比": x["f_fraction"],
            "融资余额变化占成交额": x["f_balance"],
            "分时成交方向": x["m_flow"],
            "尾盘成交方向": x["m_tail_flow"],
            **{name + "名次": x["rank_" + arm] for arm, name in blend.ARMS.items()},
            **{
                name + "独立观察入组": x["member_" + arm]
                for arm, name in blend.ARMS.items()
            },
        }


def csv(rows):
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    for column in frame.select_dtypes(include="object"):
        # Keep local spreadsheet readers from evaluating text as a formula.
        frame[column] = frame[column].map(
            lambda v: (
                "'" + v
                if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                else v
            )
        )
    return frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode(
        "utf-8-sig"
    )


def exit_notes(d):
    if "exit_risk" not in d:
        return []
    items = d["exit_risk"]["rows"]
    lines = [
        "## 如果卖出当天没有可用开盘",
        "",
        "主检验只保留按期有合格买卖开盘的 20 日收益。事后逐条检查被排除的股票周，入场受限的仍不纳入。对其余记录仅在同一时期、逐日日线完整时查找后续首次符合卖出规则的开盘。",
        "",
        "| 时段 | 原排除 | 入场受限 | 可延后计价 | 日线有缺口 | 期内未等到 | 最长延后交易日 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in items:
        lines.append(
            f"| {SAMPLES[v['epoch']]} | {v['total']} | {v['entry']} | {v['late']} | {v['gaps']} | {v['pending']} | {v['longest'] or '—'} |"
        )
    matched = sum(x["matched"] for x in items)
    if matched:
        worst = min(x["worst"] for x in items if x["matched"])
        lines.extend(
            [
                "",
                f"原定退出日开盘跌停的 {sum(x['locked'] for x in items)} 条中，{matched} 条有后续开盘可比较，{sum(x['down'] for x in items)} 条延迟后毛收益更低。与原定日按跌停开盘价计价相比，最小差值为 {worst * 100:+.2f} 个百分点。此差值是单只股票从同一入场日开始计算的收益率之差。",
            ]
        )
    return [
        *lines,
        "",
        "[所有排除记录](alpha_exits.csv)　[各因子补入前后对照](alpha_exit_effects.csv)。补入后持有期长短不同，有效周数也可能变化。只做排序稳定性检查，未扣费，不能据此推断实际成交、账户损益或通过原检验。",
        "",
    ]


def markdown(d):
    result = d["r"]
    s = result["statistics"]
    money = result["portfolios"]
    catalog = result["catalog"]
    checked = result["audit"]
    rows = d["book"]["accounts"]
    groups = result["origin"]
    minute, finance = groups["minute"], groups["financing"]
    gp = d["search"]
    new = [k for k in s["passed"] if catalog[k]["family"] != "base"]
    baseline = next(
        row
        for row in rows
        if row["arm"] == "all_mix"
        and row["scenario"] == "standard"
        and row["sample"] == "validation"
    )
    increments = result["increments"]
    covered = [money["coverage"][period]["micro_mix"] for period in blend.SAMPLES]
    weights = result["weights"]
    alone = sum(v["net_gate"] and v["used"] for v in increments["checks"].values())
    lines = [
        "# 第八期 · Alpha 因子验证记录",
        "",
        "[打开交互看板](alpha.html)　[查看方法](../ALPHA.md)　[三组模拟账户](http://127.0.0.1:8769/)",
        "",
        f"本轮共检验 49 项，含 8 项原有参照。新增 41 项有 **{len(new)} 项**通过两段历史筛查。五个固定组合有 **{len(money['passed'])} 个**同时通过收益、覆盖和风险要求。三组模拟账户继续执行各自已锁定的方案。",
        "",
        f"以标准费用下同时加入四组为例，验证期可构造 {baseline['n']} 个两年窗口，其中 {baseline['hits']} 个达到期末翻倍且开收盘回撤不超过 25%。这些窗口最多能取 {baseline['disjoint_n']} 个互不重叠的样本。2025 年初至 2026 年 12 月 11 日不足整两年，无法判定两年目标。",
        "",
        "## 扣费后账户表现",
        "",
        "每个时期均从 100 万元现金重新起步。收益为区间累计，领先为相对同期原价量账户的百分点差。上界假设个股日内高低点按最不利顺序出现，未必实际达到。",
        "",
        "| 时期 | 组合 | 累计净收益 | 领先 | 费用（元） | 开收盘回撤 | 回撤上界 | 双倍成本净收益 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    by = {(v["sample"], v["arm"], v["scenario"]): v for v in rows}
    for sample in blend.SAMPLES:
        for arm in ARM_KEYS:
            row = by[sample, arm, "standard"]
            double = by[sample, arm, "double"]
            diff = (
                f"{row['vs_price'] * 100:+.2f}".replace("-", "−")
                if arm != "price"
                else "—"
            )
            lines.append(
                f"| {SAMPLES[sample]} | {row['name']} | {percent(row['total'])} | {diff} | {row['cost_fen'] / 100:,.2f} | {drawdown(row)} | {drawdown(row, True)} | {percent(double['total'])} |"
            )
    lines.extend(
        [
            "",
            "验证期为 2022–2024 年，近期复核为 2025 年初至 2026 年 12 月 11 日。标准与双倍费用都须盈利且领先原价量，开收盘回撤和保守上界都须在 25% 内。",
            "",
            f"分时组在验证期启用 {covered[0]['active']}/{covered[0]['weeks']} 周，近期启用 {covered[1]['active']}/{covered[1]['weeks']} 周。未启用的周保留原价量排名，仍承接账户已有持仓和现金。当整段没有启用时，该段收益不能归功于分时数据。",
            "",
            f"从输入独立复算了 {weights['blend_checks']:,} 个混合评分和 {weights['single_checks']:,} 个单项组合评分。分组完全未启用时有 {weights['changed_when_inactive']} 个名次变化。[查看每周启用和退回情况](alpha_usage.csv)",
            "",
            "[36 组连续账户](alpha_comparison.csv)　[重叠的两年窗口](alpha_windows.csv)　[每日收盘权益](alpha_curves.csv)",
            "",
            "## 一次只加一个因子",
            "",
            f"逐一把 41 项新增因子以 20% 权重加入原价量模型。覆盖充足且通过两个时期盈利、领先和回撤要求的有 {alone} 项。若再要求通过主因子筛查、标准与双倍成本两种情形的周对数收益增量同时区间均为正，剩 {len(increments['passed'])} 项。该补充检验不参与原组合选择。",
            "",
            f"[查看 246 项单因子组合结果](alpha_increments.csv)　独立补充账本重放 {increments['audit']['accounts']:,} 个账户，最大差额 {increments['audit']['max_difference_fen']} 分。净收益属于加入该项后的整个账户。对照表中，相对原价量的价格贡献差加上净分红差，再减去增加的费用，等于净盈亏差。",
            "",
            *candidates(d),
            "## 因子是否还有用",
            "",
            "下面的数字衡量因子排名与未来 20 日收益排名的关系，已按事先确定的方向计算，并剔除了行业、原价量评分及四项风格指标。正值表示平均方向一致。区间包含零时，数据仍不能排除偶然性。它们不能直接换算成年化收益。",
            "",
            "| 因子 | 类别 | 验证期 | 近期复核 | 有效周数 | 结论 |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    lookup = {(r["epoch"], r["factor"]): r for r in s["totals"] if r["horizon"] == 20}
    for k in sorted(
        catalog, key=lambda k: (catalog[k]["family"] == "base", catalog[k]["family"], k)
    ):
        a, b = lookup["validation", k], lookup["recent", k]
        lines.append(
            f"| {catalog[k]['name']} | {d['kinds'][catalog[k]['family']]} | {number(a['residual'])} | {number(b['residual'])} | {a['valid']}/{a['weeks']}，{b['valid']}/{b['weeks']} | {factor_reason(k, s['checks'][k])} |"
        )
    lines += [
        "",
        "覆盖要求按两段分别计算。采用 8、13 和 26 周循环分块，每种各重抽 5,000 次，对当段可检验的全部因子构造 95% 同时区间。还要求前后组平均毛收益差为正。分组缺少可用端点的周数单独披露。",
        "",
        f"本轮搜索用了 {gp['train']['labels']:,} 条训练标签。{gp['attempts']} 条表达式中有 {gp['duplicates']} 条与已有排名重复或完全相反。保留的 6 条中，{gp['occurrences'].get('CORR20', 0)} 条含有同一价量相关项 CORR20，可能共享同一风险来源。统计区间未覆盖过去所有研究尝试。",
        "",
        "[因子定义与全部区间](alpha_factors.csv)　[完整搜索记录](alpha_search.csv)　[逐周统计](alpha_weekly.csv)　[分年和市场状态](alpha_groups.csv)",
        "",
        *exit_notes(d),
        "## 数据和复核",
        "",
        f"- [BaoStock 五分钟线](https://baostock.com/mainContent?file=pythonAPI.md) 校验了 {minute['rows']:,} 个股票日，有效 {minute['valid']:,} 个，开高低收完全吻合 {minute['strict_ohlc']:,} 个。未通过的股票日保留为空。",
        f"- [上海证券交易所](https://www.sse.com.cn/market/othersdata/margin/detail/) 与 [深圳证券交易所](https://www.szse.cn/disclosure/margin/margin/index.html) 合计 {finance['days']:,} 个交易日、{finance['rows']:,} 条融资记录。融资买入不代表全部资金流。余额核对异常时停用相关推断，深市还款额保持缺失。",
        f"- 账本覆盖 {checked['accounts']} 个账户、{checked['orders']:,} 条订单、{checked['marks']:,} 条持仓估值，最大差额 {checked['max_difference_fen']} 分。包含连续与滚动重启账户，不能把这些账户数当成独立试验次数。",
        f"- 本地方案时间为 {d['locked']}，开盘标签审查时间为 {d['clock']['locked']}。第一轮仅按开盘交易状态核算，审查发现还需按方向过滤涨跌停等限制，使用原预算重做。只采用更正版本，两轮都有档案。",
        "- 两段历史在之前的研究中已经使用过。收益可能受历史报价更正、样本选择、撮合假设及相邻观察重叠影响。前瞻观察需要另外累计。",
        "",
    ]
    if d.get("sql"):
        sql = d["sql"]
        lines.extend(
            [
                f"用另一套 [SQL 计算](../alpha/ledger_check.py) 逐日重估两套账本，合计 {sql['days']:,} 个账户交易日。最大金额差额 {sql['error']} 分，三种回撤的最大绝对差为 {sql['dd']:.3g}。基线重复出现，两年窗口相互重叠。核对使用原持仓、数量和费用，不能证明模拟成交能在实盘复制。[独立对账记录](../artifacts/alpha/ledger_check.json)",
                "",
            ]
        )
    if d.get("minute_case"):
        sample = d["minute_case"]
        lines.extend(
            [
                "## 分时资料是否可靠",
                "",
                "按信号日的公历年份分组。日线与五分钟线都按未复权口径检查。开高低收精确吻合仍要求成交量、额在容差内。低于 80% 的周按基础数据通过率计算，具体指标还要检查是否能计算。",
                "",
                "| 年份 | 股票日 | 通过核对 | 通过率 | 开高低收精确吻合 | 低于 80% 的周 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sample["years"]:
            lines.append(
                f"| {row['year']} | {row['rows']:,} | {row['valid']:,} | {row['rate']:.2%} | {row['strict']:,} | {row['insufficient']} / {row['weeks']} |"
            )
        lines.extend(
            [
                "",
                f"2025 年覆盖最低的 {sample['day']} 有 {sample['approved']}/{sample['eligible']} 只通过。按沪深成交量不符和沪市收盘不符各取代码最小的一只，另查搜狐历史行情。下表成交量统一换算成股。原件留在[抽查目录](../data/alpha/quality/paired-2025-02-14/record.json)。",
                "",
                "| 证券 | 分时合计量 | 日线量 | 搜狐量 | 分时末价 | 日线收盘 | 搜狐收盘 | 搜狐金额减日线金额（元） |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sample["examples"]:
            lines.append(
                f"| [{row['code']}]({row['url']}) | {row['volume']:,} | {row['daily_volume']:,} | {row['other_lots'] * 100:,} | {row['close']:.2f} | {row['daily_close']:.2f} | {row['other_close']:.2f} | {row['other_yuan_delta']:+.2f} |"
            )
        lines.extend(
            [
                "",
                "| 证券 | 分时合计金额（元） | 日线金额（元） | 搜狐金额（万元） |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in sample["examples"]:
            lines.append(
                f"| {row['code']} | {row['amount']:,.2f} | {row['daily_amount']:,.2f} | {row['other_wan']:,.2f} |"
            )
        lines.extend(
            [
                "",
                "以上三例的另一来源价格一致，成交量差异不超半手。成交额一例相差 96.56 元，不能只用显示精度解释。三例均被原规则隔离。本次事后抽查不能确定原始差异的原因，也没有替换计算输入。不同年份覆盖差异很大，个别时段可能仅代表资料较完整的股票。",
                "",
                "[逐周分市场检查](alpha_minutes.csv)　[被隔离的股票日及首个未通过项目](alpha_excluded.csv)",
                "",
            ]
        )
    if d.get("credit_case"):
        issue = d["credit_case"]
        lines.extend(
            [
                "## 为什么有四周没有使用某只股票的融资数据",
                "",
                f"扩展期日线中，与交易所明细匹配的 {issue['matched_dates_stocks']:,} 条活跃股票日记录里，有 1 条融资买入额高于成交额。{issue['date']} 的 {issue['code']} 贝泰妮，在[深交所原表]({issue['workbook']})的融资买入额为 {issue['buy']:,} 元。日线成交额为 {issue['turnover']:,.2f} 元，[另一家行情]({issue['quote']})显示 {issue['alternate'] / 10000:,.2f} 万元。原始资料在金额上有冲突，无法仅靠这些记录判断原因。",
                "",
                f"这一天落入 {'、'.join(issue['excluded'])} 四个观察日的窗口。该股票对应的七项融资数值都留空。没有使用第二来源修改因子。[分市场逐周覆盖](alpha_credit.csv)　[额外核对原件](../data/alpha/quality/sz.300957-2024-08-26/record.json)",
                "",
            ]
        )
    if d["paper"]:
        info = d["paper"]["info"]
        pressure = info["pressure"]
        lines.extend(
            [
                "## 12 月 25 日独立观察",
                "",
                f"300 只股票中 {pressure['both']} 只同时出现量价偏强和融资参与持续偏高，其中 {pressure['alert']} 只触发了余额差异警报。这些线索不能证明特定机构持续净买入。[查看信号证据](alpha_observation.md)",
                "",
                rf"[观察排名](alpha_observation.csv) 已独立封存。预设从 {info['entry']} 开盘起算，5 日和 20 日的出口分别为 {info['due']['5']}、{info['due']['20']} 开盘。到期且已有完整收盘档案后，运行 \`quant.py alpha follow\` 核对，观察结果不代表账户成交或收益。",
                "",
            ]
        )
    return "\n".join(lines)


def repeat_text(summary):
    n = summary["cases"]
    lines = [
        "## 这两种信号能延续多久",
        "",
        f"前次观察用 {summary['prior_first']} 至 {summary['before']} 的交易日，本次用 {summary['first']} 至 {summary['day']}。两段没有共同日期。本次同时出现两项信号的股票中，前次可核对 {summary['prior_known']} 只，前次也同时出现的有 {summary['prior_both']} 只。",
        "",
        f"量价使用最近 20 个交易日，融资买入滞后一天。两者合计涉及 {n} 个不同日期。逐次去掉一天对各项的贡献，重新计算全部股票和融资占比中位数。五日分段不前移，次日参考前收不变。{summary['always']} 只在每次复算后都保留了两项信号。",
        "",
        "| 股票 | 上一次 | 保留次数 / 可判断次数 | 去掉这些日期后量价未满足 | 去掉这些日期后融资未满足 |",
        "|---|---|---:|---|---|",
    ]

    def dates(values):
        return "、".join(d[5:] for d in values) or "无"

    for r in summary["pairs"]:
        lines.append(
            f"| {r['code']} {r['name']} | {r['prior']} | {r['kept']} / {r['known']} | {dates(r['price_lost'])} | {dates(r['funding_lost'])} |"
        )
    lines.extend(
        [
            "",
            "这是事后解释。若两项都不再满足，两列都会计入该日期。不同复算共用绝大多数数据，保留比例不能解释为上涨概率。未进入前一次可比范围的股票标为资料不足。[300 只股票的逐日去除结果](alpha_persistence.csv)",
            "",
        ]
    )
    return lines


def observation_files(watch, catalog):
    """A dated cross section made available independently of historical testing."""
    rows = watch["stocks"]
    info = watch["info"]
    guard(
        len(rows) == 300 and not info["trade"] and len(catalog) == 49,
        "独立观察资料不完整",
    )
    pair = [r for r in rows if r["pressure"] == r["participation"] == 1]
    aligned = info["pressure"]
    keys = sorted(catalog)
    details = [
        {
            "观察日": info["date"],
            "证券": r["code"],
            "名称": r["name"],
            **{f"{k} · {catalog[k]['name']}": r[k] for k in keys},
        }
        for r in rows
    ]
    lines = [
        f"# {info['date']} 收盘后的独立观察",
        "",
        f"量价持续偏强 {aligned['pressure']} 只，融资参与持续偏高 {aligned['participation']} 只。两项同时出现 {len(pair)} 只，其中 {aligned['alert']} 只触发了融资余额警报。这些数据不能确认机构持续净买入。",
        "",
        f"观察记录封存于 {info['locked'][:19].replace('T', ' ')}（上海时间）。融资数据截至 {info['inputs']['origin']['credit']['last']}。本表只记录当时可见的信息，不生成委托。",
        "",
        "[300 只股票的排名](alpha_observation.csv)　[49 项指标的当日数值](alpha_values.csv)　[方法与局限](../ALPHA.md)　[原模拟盘](../FORWARD.md)",
        "",
        "## 两类信号同时出现的股票",
        "",
        "| 股票 | 融资买入占比 | 全天成交方向 | 尾盘成交方向 | 融资余额 | 分时开高低收 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for r in pair:
        state = (
            "有差异"
            if r["_credit_alert"]
            else ("缺失" if r["f_balance"] is None else "可观察")
        )
        exact = "精确吻合" if r["_strict"] else "未精确吻合"
        lines.append(
            f"| {r['code']} {r['name']} | {percent_plain(r['f_fraction'])} | {number(r['m_flow'])} | {number(r['m_tail_flow'])} | {state} | {exact} |"
        )
    minute = info["inputs"]["minute"]
    lines.extend(
        [
            "",
            "成交方向按每五分钟的涨跌给成交额加正负号，再除以该时段的总成交额。尾盘看最后半小时。负值表示下跌时段的成交额更大。它无法识别下单者，也不能当作实际净流出金额。",
            "",
            f"当天 {minute['valid']} 只通过分时完整性与日线容差检查，其中 {sum(bool(r['_strict']) for r in rows)} 只的开、高、低、收均精确吻合。高低价偏差单独留档，五分钟因子不使用分时高低价。",
            "",
            "## 融资资料覆盖",
            "",
            "| 市场 | 股票 | 买入额可用 | 余额可观察 | 有余额差异 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for prefix, label in [("sh.", "沪市"), ("sz.", "深市")]:
        group = [r for r in rows if r["code"].startswith(prefix)]
        lines.append(
            f"| {label} | {len(group)} | {sum(r['f_fraction'] is not None for r in group)} | {sum(r['f_balance'] is not None for r in group)} | {sum(r['_credit_alert'] for r in group)} |"
        )
    lines.extend(
        [
            "",
            "沪市逐日余额变化与买入、还款无法核平的窗口，停用余额指标。深市未提供逐股还款额，余额可观察也无法按沪市方法完成核对。空白是资料不足或不符合规则。CSV 中状态 1 表示偏强，0 表示不一致，−1 表示偏弱，2 表示资料不足。",
            "",
            *(repeat_text(watch["repeat"]) if "repeat" in watch else []),
            *(watch_lines(watch["solo"]) if "solo" in watch else []),
            "## 后续核对",
            "",
            f"预定从 {info['entry']} 开盘起算。5 个交易日后是 {info['due']['5']}，20 个交易日后是 {info['due']['20']}。到期收盘后，须先有完整已核验日线档案，再用 `.venv/bin/python -s quant.py alpha follow` 读取。一次截面的毛收益无法代表实际成交或稳定盈利。",
            "",
        ]
    )
    return {
        "alpha_observation.md": "\n".join(lines).encode(),
        "alpha_observation.csv": csv(list(_stocks(rows))),
        "alpha_values.csv": csv(details),
    }


def publish_observation():
    proof = storage.confirm(shadow.HERE, shadow.inputs())
    info = dict(read(shadow.DETAIL), locked=proof["created"])
    catalog = design.catalog(read(training.SEARCH))
    stocks = pd.read_parquet(shadow.TABLE)
    repeat, table = persistence.review(stocks)
    data = {"info": info, "stocks": _record(stocks, catalog), "repeat": repeat}
    if extra_watch.COMPLETE.is_file():
        single, data["solo"] = extra_watch.check()
    assets = observation_files(data, catalog)
    if "solo" in data:
        assets["alpha_single_watch.csv"] = solo_csv(single, catalog)
    assets["alpha_persistence.csv"] = csv(table)
    for path, content in assets.items():
        write(REPORT / path, content)
        guard((REPORT / path).read_bytes() == content, "前瞻记录导出不一致")


def files(d, weekly):
    result = {
        "alpha.html": page(d).encode(),
        "alpha.md": markdown(d).encode(),
        "alpha_factors.csv": csv(factor_rows(d)),
        "alpha_increments.csv": csv(incremental(d)),
        "alpha_search.csv": csv(attempts(d["search"])),
        "alpha_comparison.csv": csv([comparison(r) for r in d["book"]["accounts"]]),
        "alpha_windows.csv": csv([comparison(r, True) for r in d["book"]["windows"]]),
        "alpha_curves.csv": csv(curves(d["book"]["nav"])),
        "alpha_weekly.csv": csv(weekly),
        "alpha_groups.csv": csv(
            [
                {"group": g, **r}
                for g, z in d["r"]["statistics"]["groups"].items()
                for r in z
            ]
        ),
    }
    if d["paper"]:
        result.update(observation_files(d["paper"], d["r"]["catalog"]))
    return result


def material():
    stamp = run.done()
    done = read(run.SUMMARY)
    guard(done["id"] == read(PLAN)["id"] and not done["promotion"], "研究版本错误")
    ledger = read(run.BOOKS / "summary.json")
    guard(
        done["audit"] == ledger["audit"] and ledger["audit"]["max_difference_fen"] == 0,
        "账本摘要或核对差额异常",
    )
    source = {
        "run": sha(run.FINISH),
        "search": sha(training.SEARCH),
        "cpu": sha(CPU) if CPU.exists() else None,
        "trees": sha(TREES) if TREES.exists() else None,
        **{
            k: sha(HERE / k)
            for k in ["dashboard.html", "app.js", "style.css", "report.py"]
        },
    }
    view = None
    stocks = None
    if shadow.DETAIL.is_file():
        proof = storage.confirm(shadow.HERE, shadow.inputs())
        source["observation"] = sha(shadow.HERE / "complete.json")
        view = read(shadow.DETAIL)
        view["locked"] = proof["created"]
        stocks = pd.read_parquet(shadow.TABLE)
    d = payload(
        done,
        ledger,
        read(training.SEARCH),
        stamp["created"],
        observation=view,
        stocks=stocks,
    )
    if ledger_check.PATH.exists():
        check = read(ledger_check.PATH)
        source["sql_receipt"] = sha(ledger_check.PATH)
        guard(
            check["sources"]
            == {
                "run": source["run"],
                "sql": sha(HERE / "ledger_check.py"),
                "bars": {k: sha(p) for k, p in ledger_check.BARS.items()},
            },
            "独立 SQL 核对输入不符",
        )
        books = check["results"]
        for key, ref in (
            ("ledgers", done["audit"]),
            ("increment_ledgers", done["increments"]["audit"]),
        ):
            guard(
                all(
                    books[key][k] == ref[k]
                    for k in ("accounts", "days", "orders", "marks", "payments")
                )
                and books[key]["max_money_error_fen"] == 0
                and books[key]["max_drawdown_error"] < 1e-12,
                "SQL 对账范围或结果变化",
            )
        d["sql"] = {
            "days": sum(v["days"] for v in books.values()),
            "error": max(v["max_money_error_fen"] for v in books.values()),
            "dd": max(v["max_drawdown_error"] for v in books.values()),
        }
    source.update(
        credit_review=sha(HERE / "credit_review.py"),
        quote_check=sha(credit_review.ISSUE / "complete.json"),
    )
    d["credit_case"], coverage = credit_review.review(
        pd.read_parquet(run.HERE / "factors.parquet")
    )
    source.update(
        minute_review=sha(HERE / "minute_review.py"),
        minute_check=sha(minute_review.ISSUE / "complete.json"),
    )
    d["minute_case"], markets, excluded = minute_review.review(done["origin"]["minute"])
    if d["paper"]:
        source.update(
            persistence=sha(HERE / "persistence.py"), prior=sha(persistence.SOURCE)
        )
        d["paper"]["repeat"], table = persistence.review(stocks)
        if extra_watch.COMPLETE.is_file():
            source["single_observation"] = sha(extra_watch.COMPLETE)
            single, d["paper"]["solo"] = extra_watch.check()
    source["periods"] = sha(HERE / "periods.py")
    d["annual"] = periods.tables(
        ledger,
        read(run.HERE / "increment_ledgers" / "summary.json"),
        done["increments"],
        blend.ARMS,
    )
    weekly = pd.read_parquet(run.HERE / "weekly.parquet")
    source["exit_risk"] = sha(HERE / "exit_risk.py")
    source["exit_daily"] = {k: sha(v) for k, v in ledger_check.BARS.items()}
    rows, cases, sensitivity = exit_risk.review(done["catalog"], weekly)
    d["exit_risk"] = {
        "rows": rows,
        "effects": sensitivity.astype(object)
        .where(sensitivity.notna(), None)
        .to_dict("records"),
    }
    detail, effects = exit_risk.display(cases, sensitivity, done["catalog"])
    assets = files(d, weekly)
    assets["alpha_exits.csv"] = csv(detail)
    assets["alpha_exit_effects.csv"] = csv(effects)
    assets["alpha_annual.csv"] = annual_csv(d["annual"], done["catalog"])
    if d["paper"] and "solo" in d["paper"]:
        assets["alpha_single_watch.csv"] = solo_csv(single, done["catalog"])
    if d["paper"]:
        assets["alpha_persistence.csv"] = csv(table)
    assets["alpha_credit.csv"] = csv(coverage)
    assets["alpha_minutes.csv"] = csv(markets)
    assets["alpha_excluded.csv"] = csv(excluded)
    usage = pd.read_parquet(run.HERE / "usage.parquet")
    usage["arm"] = usage.arm.map(blend.ARMS)
    usage["epoch"] = usage.epoch.map(SAMPLES)
    assets["alpha_usage.csv"] = csv(
        usage.rename(
            columns={
                "epoch": "时期",
                "signal": "信号日",
                "execute": "执行日",
                "rows": "股票数",
                "arm": "组合",
                "registered_factors": "登记因子数",
                "observed_factors": "覆盖足够的因子数",
                "active": "当周启用",
                "used": "使用新增组的股票数",
                "fallback": "该组退回原价量的股票数",
                "changed_rank": "相对原价量的名次变动股数",
            }
        )
    )
    return source, assets


def render():
    dependencies, assets = material()
    for k, data in assets.items():
        write(REPORT / k, data)
    write(
        EXPORTS,
        {"inputs": dependencies, "exports": {k: sha(REPORT / k) for k in assets}},
    )


def verify():
    info = read(EXPORTS)
    dependencies, assets = material()
    guard(
        info["inputs"] == dependencies and set(assets) == set(info["exports"]),
        "导出版本或清单变化",
    )
    for k, content in assets.items():
        guard(
            sha(REPORT / k) == info["exports"][k]
            and (REPORT / k).read_bytes() == content,
            "导出文件不符 " + k,
        )
