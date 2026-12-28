"""Generate an offline Chinese report from audited ledgers. No broker connection or web assets."""

import argparse
import json
import re

import pandas as pd

from attribution import diagnostics
from evaluation import OUT, latest
from ingest import DATA, ROOT, sha
from integrity import submission
from reconcile import checked

TITLES = {
    "equal": "动态等权账户",
    "momentum": "60 日动量",
    "alpha": "机器学习",
    "buffered": "机器学习·低换手",
    "defensive": "低波动与趋势",
    "H00300": "沪深 300 全收益",
    "H00984": "沪深 300 等权全收益",
    "000300": "沪深 300 价格",
}
REASONS = {
    "loss": "扣费后亏损或持平",
    "benchmark": "未跑赢全收益基准",
    "double": "双倍交易成本后未盈利",
    "prefunded": "仅用原有现金时未盈利",
    "drawdown": "最大回撤超过 25%",
    "basket": "完整目标周数不足 95%",
}
STAGES = {"validation": "验证期", "test": "开发测试期", "all": "完整开发期", "reserved": "保留期"}
SCENARIOS = {"standard": "标准成本", "double": "双倍成本", "prefunded": "预留现金"}


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def point(x):
    return f"{x * 100:+.2f} 个百分点"


def describe_failures(failures):
    return "，".join(f"{STAGES[t]}{REASONS[r]}" for t, r in (x.split(":") for x in failures)) or "通过"


def serialize(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )


def dashboard_source(*, home=False):
    template = (ROOT / "dashboard.html").read_text(encoding="utf-8")
    link = ""
    if (OUT / "growth" / "completed.json").is_file() and (ROOT / "reports/growth.html").is_file():
        link = '<a id="growthLink" href="growth.html">二期 · 两年翻倍检验 ↗</a>'
    if (OUT / "regime/completed.json").is_file() and (ROOT / "reports/regime.html").is_file():
        link += '<a id="regimeLink" href="regime.html">三期 · 市场环境识别 ↗</a>'
    if (OUT / "rotation/completed.json").is_file() and (ROOT / "reports/rotation.html").is_file():
        link += '<a id="rotationLink" href="rotation.html">四期 · 行业轮动 ↗</a>'
    if (OUT / "disclosures/inference.json").is_file() and (ROOT / "reports/notices.html").is_file():
        link += '<a id="noticesLink" href="notices.html">本地 AI · 公告阅读 ↗</a>'
    if (OUT / "surprise/snapshot.json").is_file() and (ROOT / "reports/surprise.html").is_file():
        link += '<a id="surpriseLink" href="surprise.html">五期 · AI 业绩超预期 ↗</a>'
    if (OUT / "quality/completed.json").is_file() and (ROOT / "reports/quality.html").is_file():
        link += '<a id="qualityLink" href="quality.html">五期 · AI 选股检验 ↗</a>'
    if (OUT / "flow/exports.json").is_file() and (ROOT / "reports/flow.html").is_file():
        link += '<a id="flowLink" href="flow.html">六期 · 资金及多因子选股 ↗</a>'
    if (OUT / "quxian/summary.json").is_file() and (ROOT / "reports/quxian.html").is_file():
        link += '<a href="quxian.html">曲线超哥 · ETF 验证 ↗</a>'
    if (OUT / "breadth/exports.json").is_file() and (ROOT / "reports/breadth.html").is_file():
        link += '<a id="breadthLink" href="breadth.html">市场广度 ↗</a>'
    if (ROOT / "reports/forward.html").is_file():
        link += '<a id="forwardLink" href="forward.html">七期 · 模拟盘 ↗</a>'
    if (ROOT / "reports/alpha.html").is_file() and (OUT / "alpha/r1/complete.json").is_file():
        link += '<a id="alphaLink" href="alpha.html">八期 · Alpha 因子研究 ↗</a>'
    if (ROOT / "reports/p0.html").is_file() and (OUT / "p0/v2.1/exports.json").is_file():
        link += '<a id="p0Link" href="p0.html">八期 · 资金与量价复核 ↗</a>'
    if (ROOT / "reports/p0lab.html").is_file() and (OUT / "p0lab/r3/exports.json").is_file():
        link += '<a id="labLink" href="p0lab.html">八期 · 选股与成本对照 ↗</a>'
    if (ROOT / "reports/paper_compare.html").is_file():
        link += '<a id="compareLink" href="paper_compare.html">同花顺模拟对照 ↗</a>'
    if (ROOT / "reports/adapt.html").is_file() and (OUT / "adapt/v1.1/exports.json").is_file():
        link += '<a id="adaptLink" href="adapt.html">行情与策略对照 ↗</a>'
    if (ROOT / "reports/market_cycle.html").is_file() and (ROOT / "reports/market_cycle.json").is_file():
        link += '<a id="cycleLink" href="market_cycle.html">牛熊判断 ↗</a>'
    if (ROOT / "reports/system_review.html").is_file() and (ROOT / "reports/system_review.json").is_file():
        link += '<a id="reviewLink" href="system_review.html">交易系统体检 ↗</a>'
    portal = ""
    if home and (ROOT / "reports/forward.html").is_file():
        if (ROOT / "reports/plan_20261229.html").is_file():
            link += '<a id="nextSessionLink" href="plan_20261229.html">12 月 29 日模拟策略</a>'
        portal = (ROOT / "home_links.html").read_text(encoding="utf-8")
        # Only publish links to modules with a local report. A new module remains
        # in the phase menu until it is assigned a place on the start page.
        ready = set(re.findall(r'href="([^"]+)"', link))
        portal = re.sub(
            r'<a [^>]*href="([^"]+)"[^>]*>.*?</a>',
            lambda m: m[0] if m[1].startswith("http://127.0.0.1:") or m[1].split("#")[0] in ready else "",
            portal,
        )
        used = set(re.findall(r'href="([^"]+)"', portal))
        link = re.sub(
            r'<a [^>]*href="([^"]+)"[^>]*>.*?</a>',
            lambda m: "" if m[1] in used else m[0],
            link,
        )
        template = template.replace("<h1>沪深 300 周度策略检验</h1>", "<h2>沪深 300 周度策略检验</h2>")
        template = template.replace("<title>沪深 300 周度研究</title>", "<title>A 股量化系统</title>")
    return template.replace("<!--HOME-->", portal).replace("<!--GROWTH-->", link)


def build(holdout=False, bundle=None):
    file = latest(holdout)
    root = file.parent
    info = json.loads(file.read_bytes())
    audit = json.loads((root / "audit.json").read_bytes())
    checked(all(a["max_difference_fen"] == 0 for a in audit.values()), "unaudited account")
    data = DATA / ("all" if holdout else "dev")
    manifest = json.loads((data / "manifest.json").read_bytes())
    features = json.loads((data / "features.json").read_bytes())
    fit = json.loads((data / "scores.json").read_bytes())
    checked(
        manifest["snapshot"] == info["snapshot"] and info["score_sha256"] == fit["sha256"], "wrong data"
    )
    bench = pd.read_parquet(DATA / ("benchmarks_all.parquet" if holdout else "benchmarks.parquet"))
    main = "reserved" if holdout else "all"
    first, last = info["periods"][main]
    dates = bench.loc[first:last].index.tolist()
    prev = bench.index[bench.index.get_loc(dates[0]) - 1]
    curves = {c: bench.loc[prev:last, c].tolist() for c in bench}
    balances = {}
    for name, scenarios in info["results"].items():
        for sc in scenarios:
            account = root / name / sc
            path = account / "nav.parquet"
            expected = json.loads((account / "reconciliation.json").read_bytes())["files"]["nav"]
            checked(sha(path) == expected and f"{name}/{sc}" in audit, "changed equity file")
            df = pd.read_parquet(path)
            checked(df.date.tolist() == dates, "graph dates")
            curves[name + "_" + sc] = [info["config"]["capital_cny"], *(df.equity / 100).tolist()]
            # Keep the account identity check in integer fen. Market value is the residual.
            checked(
                (df.cash + df.receivable + df.market == df.equity).all(), "unbalanced NAV for display"
            )
            balances[name + "_" + sc] = df[["cash", "receivable", "positions"]].to_numpy().tolist()
    stats = manifest["summary"]
    results = info["results"]
    selected = info["candidate"]
    primary = selected or max(
        (k for k in results if k != "equal"), key=lambda k: results[k]["standard"][main]["total"]
    )
    complete = (OUT / "reserved-completed.json").is_file()
    seal = submission() if complete else None
    if holdout:
        message = "通过保留期检验" if selected else "未通过保留期检验"
        status = "仅可继续模拟观察" if selected else "停止升级，保持研究状态"
    elif selected:
        message = "开发期选出一个候选"
        status = (
            ("该候选已通过保留期检验" if seal["eligible"] else "该候选随后未通过保留期检验")
            if seal
            else "待独立检验"
        )
    else:
        message, status = "开发期无合格候选", "继续研究"
    attribution = {}
    for name, cases in results.items():
        attribution[name] = {sc: diagnostics(holdout, name, sc)["sections"] for sc in cases}
    check_path = ROOT / "reports" / "price-check.json"
    fund = json.loads(check_path.read_bytes()) if check_path.exists() else None
    obs_path = ROOT / "reports/freshness.json"
    observed = json.loads(obs_path.read_bytes()) if obs_path.exists() else None
    if observed:
        record = ROOT / observed["source_folder"]
        checked(
            sha(record / "receipt.json") == observed["receipt_sha256"]
            and json.loads((record / "review.json").read_bytes()) == observed
            and not observed["signal_generated"],
            "invalid observation",
        )
    retrained_path = ROOT / "reports/replay-clean.json"
    retrained = json.loads(retrained_path.read_bytes()) if retrained_path.is_file() else None
    if retrained:
        checked(
            retrained["run_id"] == json.loads(latest().read_bytes())["run_id"]
            and not retrained["model_cache_used"]
            and retrained["status"] == "pass"
            and retrained["replay_code"] == sha(ROOT / "reproduce.py"),
            "stale reproduction",
        )
    extra = OUT / "etf_dev/diagnostic.json"
    etf = json.loads(extra.read_bytes()) if extra.is_file() else None
    if etf:
        checked(
            all(sha(ROOT / p) == digest for p, digest in etf["inputs"].items()), "outdated ETF evidence"
        )
        etf = {
            key: {strategy: item["overall"] for strategy, item in data.items()}
            for key, data in etf["results"].items()
        }
    data_json = {
        **info,
        "primary": primary,
        "main": main,
        "titles": TITLES,
        "stages": STAGES,
        "scenarios": SCENARIOS,
        "curves": curves,
        "balances": balances,
        "dates": [prev, *dates],
        "checks": stats,
        "connected": complete,
        "breakdown": attribution,
        "cross": fund,
        "observed": observed,
        "retrained": retrained,
        "etf": etf,
        "weeks": len(fit["fits"]),
        "feature_count": features["width"],
        "message": message,
        "status": status,
        "errors": {n: describe_failures(v) for n, v in info["failures"].items()},
        "ledger_count": len(audit),
        "account_days": sum(a["days"] for a in audit.values()),
    }
    text = dashboard_source()
    filename = "reserved" if holdout else "research"
    output = ROOT / "reports" / f"{filename}.html"
    output.write_text(text.replace("/*DATA*/null", serialize(data_json)), encoding="utf-8")
    if bundle is not None:
        bundle[info["phase"]] = data_json
    title = f"# 沪深 300 周频量化研究 · {dates[0]} 至 {dates[-1]}"
    control = results[primary]["standard"][main]
    main_attr = attribution[primary]["standard"][main]
    other = (
        ""
        if not complete
        else (" · [对照开发期](research.md)" if holdout else " · [查看保留期](reserved.md)")
    )
    references = "reserved_adjustments.json" if holdout else "adjustments.json"
    condition = (
        "本次只检验开发期锁定的单个候选，按整个保留期评判，等权对照不参与选拔。"
        if holdout
        else "两个开发区间各自检验，等权对照不参与选拔。"
    )
    timing = (
        "保留期从现金重新开始，只对锁定规则打分，未重训机器学习模型。"
        if holdout
        else "机器学习只使用已到期标签。2023 年承接 2022 年末持仓，开发期多方案比较有选择偏差。"
    )
    lines = [
        title,
        "",
        f"**{message}。{status}。** 历史模拟，未接入券商，不能推断未来收益。",
        "",
        f"初始资金为 {info['config']['capital_cny']:,} 元。{len(dates)} 个交易日，"
        f"{len(fit['fits'])} 次周度信号。除指数外均扣除佣金、印花税、过户费与滑点，并预留红利税。",
        "",
        f"[打开交互报告]({filename}.html) · [详细指标](../{file.relative_to(ROOT)}) · "
        f"[逐日对账](../{(root / 'audit.json').relative_to(ROOT)}) · [协议](../experiment.json){other}",
        "",
        f"**{TITLES[primary]}** 按标准成本累计 {pct(control['total'])}，同期沪深 300 全收益 {pct(control['benchmark_total'])}，"
        f"相差 {point(control['total_excess'])}。最大回撤 {pct(control['drawdown'])}。"
        f"账户期末权益为 {control['end_equity']:,.2f} 元，含尚未卖出的持仓。",
        "",
        "## 年度表现与损益来源",
        "",
        "| 年份 | 策略累计 | 沪深 300 全收益 | 差额 | 策略最大回撤 | 平均仓位 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(k for k in info["periods"] if k.isdigit()):
        y = results[primary]["standard"][key]
        label = key if y["last"][5:] >= "12-28" else key + " 至 " + y["last"][5:]
        lines.append(
            f"| {label} | {pct(y['total'])} | {pct(y['benchmark_total'])} | {point(y['total_excess'])} | "
            f"{pct(y['drawdown'])} | {pct(y['mean_stock_weight'])} |"
        )
    lines += [
        "",
        f"股价损益 {main_attr['price']:+,.2f} 元，分红减预留税款 {main_attr['distribution']:+,.2f} 元，"
        f"交易成本 {main_attr['cost']:,.2f} 元，净损益 **{main_attr['profit']:+,.2f} 元**。"
        f"保持交易数量不变，加回交易成本后的累计收益为 {pct(main_attr['before_cost'])}。",
        "",
        f"共 {main_attr['months']} 个自然月，其中 {main_attr['positive']} 个月盈利，首尾可能为不完整月份。"
        f"最差月为 {main_attr['worst_month']}，收益 {pct(main_attr['worst_return'])}。最长连续 {main_attr['streak']} 个交易日处于前高下方，"
        f"最差的连续 242 个交易日收益为 {pct(main_attr['worst_242'])}。",
        "",
        f"若每日按前一日收盘的实际股票仓位持有沪深 300 全收益指数，其余资金零利息，估算收益为 {pct(main_attr['proxy'])}。"
        "这是忽略交易成本、成交时点和整手限制的诊断，无法据此直接归因或下单。",
        "",
        f"相对基准的年化财富比变动 95% 分块重抽样区间为 {pct(control['relative_interval'][0])} 至 {pct(control['relative_interval'][1])}。"
        "它和累计收益率之差、两个年化收益率之差是三种不同的口径。",
        "",
    ]
    for stage in [main] if holdout else [main, "validation", "test"]:
        a, b = results[primary]["standard"][stage]["first"], results[primary]["standard"][stage]["last"]
        lines += [
            f"## {STAGES[stage]} {a} 至 {b}",
            "",
            "| 组合 | 累计 | 年化 | 年化超额 | 最大回撤 | 年化单边换手 | 双倍成本累计 | 预留现金累计 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name in ["H00300", "H00984", "000300", *results.keys()]:
            if name in results:
                std = results[name]["standard"][stage]
                turn = f"{std['annual_turnover']:.2f} 倍"
                stress = pct(results[name]["double"][stage]["total"])
                pre = pct(results[name]["prefunded"][stage]["total"])
            else:
                std = info["benchmark"][name][stage]
                turn = stress = pre = "—"
            lines.append(
                f"| {TITLES[name]} | {pct(std['total'])} | {pct(std['cagr'])} | "
                f"{point(std['annual_excess'])} | {pct(std['drawdown'])} | {turn} | {stress} | {pre} |"
            )
        lines += [""]
    lines += [
        "## 为什么通过或淘汰",
        "",
        condition + "累计净收益与相对沪深 300 全收益的超额都须大于零，"
        "双倍交易成本和仅使用原有现金的情景也须盈利。最大回撤不得超过 25%，完整 20 只目标的周数不低于 95%。"
        "实际持股受整手、停牌、涨跌停和现金限制，可能偏离目标。",
        "",
    ]
    for name, errs in info["failures"].items():
        lines.append(f"- **{TITLES[name]}**　{describe_failures(errs)}。")
    lines += [
        "",
        "## 持仓与交易质量",
        "",
        "| 组合 | 平均仓位 | 平均持股数 | 订单成交率 | 交易成本合计 | 平均周度 Rank IC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, sc in results.items():
        s = sc["standard"][main]
        ic = f"{s['ic']:.3f}" if s.get("ic") is not None else "—"
        lines.append(
            f"| {TITLES[name]} | {pct(s['mean_stock_weight'])} | {s['mean_names']:.1f} | "
            f"{pct(s['fill_rate'])} | {s['fee_total']:,.2f} 元 | {ic} |"
        )
    lines += [
        "",
        "## 如何解读",
        "",
        "- 沪深 300 全收益 H00300 是主要对照，包含红利再投资。H00984 为独立等权全收益指数，000300 仅展示价格变化。"
        "本地等权账户按相同本金和费用模拟，整手限制会留下现金。",
        "- 标准情形假设同一开盘先卖后买，属于乐观近似。预留现金情形不使用当天卖出款，按信号日晚可知的最高委托价预留资金。"
        "双倍成本将四类交易成本一并乘二。净值按最后一个交易日收盘估值，未强制清仓。",
        "- 红利按税前金额入账，对现金和送股面值统一预留 20%，未按个人持有期限返还。送转不足一股向下取整。放弃配股，现金不计息。"
        "日线无法验证开盘队列、逐笔成交和实际税单。",
        "- 仅使用当时已生效或次日确定生效的样本。原始数据是事后取得的历史版本，供应商回补、晚发和细小口径差异无法完全排除。"
        "因子与训练标签使用截至当日的除权参考价链，账户按未复权价和公司行动独立记账。",
        "- "
        + timing
        + "年度收益按前一收盘净值计算。年化超额为两者年化收益率之差，夏普按无风险收益为零、每年 242 个交易日计算。",
        "",
        "## 数据与复算",
        "",
        f"- {stats['symbols']} 个历史代码，{stats['rows']:,} 行日线，成分股期间缺口 {stats['member_gaps']} 条。"
        f"公司行动记录 {stats['distributions']['events']:,} 条，另有 {stats['distributions']['rights_not_taken']} 次不认配股。",
        f"- {len(audit)} 本账，{data_json['account_days']:,} 个账户交易日。逐笔核算、逐日复算差额为 0 分。",
        f"- 数据快照 `{info['snapshot']}`。详见[公司行动校核](../{references})、[周调仓核对](week-2021-06-11.json)"
        "与[复现说明](../README.md)。",
        "",
    ]
    if holdout:
        lines.append(
            "保留期三起吸收合并按退市日换股，上市前限制卖出，比例及证据见[换股记录](../conversions.json)。"
        )
    if fund:
        lines.append(
            f"六份基金报告核对 {fund['unique_stocks']} 只证券，共 {fund['exact']:,}/{fund['matched']:,} 个期末估值一致。[核对明细](price-check.json)"
        )
    (ROOT / "reports" / f"{filename}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)
    return output


def etf_report():
    path = OUT / "etf_dev/diagnostic.json"
    if not path.is_file():
        return
    x = json.loads(path.read_bytes())
    checked(x["phase"] == "development_only" and x["spec"]["end"] == "2024-12-31", "ETF boundary")
    lines = [
        "# 宽基 ETF 仓位对照",
        "",
        "**单独调整仓位，能否稳定改善收益？** 第一段的收益略高，第二段略低。两段的最大回撤均有下降，仍超过 36%。"
        "这是在主策略未通过保留期后提出的开发诊断，未使用 2025 年起的 ETF 行情，也没有重新参加主策略选拔。",
        "",
        "[返回看板](index.html) · [事先记录的对照规则](../etf_experiment.json) · [数值与输入指纹](../artifacts/etf_dev/diagnostic.json)",
        "",
        "两个时间段分别投入 100 万元模拟现金，按同一只沪深 300 ETF 的未复权市场成交价格核算。"
        "买入持有情形将已到账的分红在下一次周信号后再投资。调仓情形沿用主试验的 120 日均线、98% 或 49% 目标仓位，以及 1 个百分点的免调仓区间。",
        "",
        "| 区间 | 规则 | 累计收益 | 最大回撤 | 标准交易成本 | 成交笔数 | 双倍成本后累计 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    years = []
    for period, label in [("early", "2015–2020"), ("comparison", "2021–2024")]:
        item = x["results"][period]
        for rule, title in [("hold", "买入持有"), ("timing", "按均线调整仓位")]:
            std = item[rule + "1"]["overall"]
            stress = item[rule + "2"]["overall"]
            lines.append(
                f"| {label} | {title} | {pct(std['total'])} | {pct(std['drawdown'])} | "
                f"{std['costs']:,.2f} 元 | {std['filled']} | {pct(stress['total'])} |"
            )
        for year, a in item["hold1"]["slices"].items():
            b = item["timing1"]["slices"][year]
            years.append(
                f"| {year}–{int(year) + 1} | {pct(a['total'])} | {pct(b['total'])} | "
                f"{point(b['total'] - a['total'])} |"
            )
    lines += [
        "",
        "## 每两年拆开看",
        "",
        "各段内连续记账，收益从起点前一交易日收盘权益计算。",
        "",
        "| 区间 | 持有 | 调仓 | 调仓减持有 |",
        "|---|---:|---:|---:|",
        *years,
        "",
        "## 如何核对",
        "",
        "- 使用 2014 年起的数据预热，周末最后一个交易日收盘生成目标。按下个交易日开盘价做账，资金不足向下减至整手。"
        "按 100 份一手和 0.001 元最小价格变动计算。股票 ETF 的交易单位与交易机制参照[上交所说明](https://etf.sse.com.cn/fund/quertion/)。",
        "- 交易佣金按每笔万分之三、最低 5 元，滑点按单边万分之五。模拟中不另加股票卖出印花税、股票过户费或个人分红税，基金运作费用已反映在市场价格中。"
        "这些是研究假设，个人实际成本仍需核验。[上交所投资者教育资料](https://edu.sse.com.cn/best/article/mcontent/c/4731115.shtml)",
        "- 2015 至 2024 年共 10 次分红。按登记日持有份额确定权益，确认到账前不可用于买入。对照[基金分红送配表](https://fund.stockstar.com/funds/f10/fundfh_510300.html)"
        "和[历史分红记录](https://basic.10jqka.com.cn/510300/bonus.html)，与本地除息参考价变动核对。2024 年同一次分派的重复行只取一次。",
        "- ETF 市场价格会受折溢价、持仓比例和交易时点影响。这张表是两种可模拟执行方式的比较，与全收益指数并非同一口径。",
        "",
    ]
    (ROOT / "reports/etf.md").write_text("\n".join(lines), encoding="utf-8")


def dashboard():
    etf_report()
    bundle = {}
    build(False, bundle)
    if (OUT / "reserved-completed.json").is_file():
        build(True, bundle)
    page = ROOT / "reports" / "index.html"
    page.write_text(
        dashboard_source(home=True).replace("/*DATA*/null", serialize(bundle)),
        encoding="utf-8",
    )
    print(page)
    return page


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--dashboard", action="store_true")
    args = p.parse_args()
    if args.dashboard:
        dashboard()
    else:
        build(args.holdout)
