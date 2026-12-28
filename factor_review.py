"""Read-only diagnostics on existing 2017–24 inputs. No new scoring or account rules."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from growth.design import design, load
from growth.inputs import market
from growth.model import EXTRA_COLS, SCORE_NAMES, inputs, read_scores
from growth.study import completed
from ingest import ROOT
from reconcile import checked


def split_counts(folder, columns):
    """Count models using the input at least once, not repeated splits or gain."""
    counts = pd.DataFrame(0, index=columns, columns=["price", "rich", "tail"])
    meta = load(folder / "scoring.json")
    for fit in meta["fits"]:
        n = fit["n_features"]
        arm = fit["arm"]
        checked(n == (158 if arm == "price" else 173), "model width")
        lines = (folder / "models" / fit["name"]).read_text().splitlines()
        expected = "feature_names=" + " ".join(f"Column_{i}" for i in range(n))
        checked(expected in lines, "feature order")
        used = {
            int(i)
            for ln in lines
            if ln.startswith("split_feature=")
            for i in ln.split("=", 1)[1].split()
        }
        checked(used and min(used) >= 0 and max(used) < n, "invalid split")
        counts.loc[[columns[i] for i in used], arm] += 1
    totals = pd.Series([fit["arm"] for fit in meta["fits"]]).value_counts().to_dict()
    checked(totals == dict.fromkeys(counts.columns, 102), "fit count")
    counts.loc[EXTRA_COLS, "price"] = np.nan
    return counts


def read_data():
    folder, research, _ = completed()
    m = market()
    z = read_scores(m, folder)
    # Rebuild the exact inputs to the second-stage LightGBM models, including
    # the per-week ranks of the 15 extras. Validate labels against the archive.
    extra, labels, _, wide = inputs(m, design())
    pd.testing.assert_frame_equal(
        labels, pd.read_parquet(folder / "training_outcomes.parquet"), check_exact=True
    )
    ids = extra.t.ge(z.t.min()).to_numpy()
    pd.testing.assert_frame_equal(
        extra.loc[ids, ["t", "j"]].reset_index(drop=True), z[["t", "j"]]
    )
    columns = load(m.path / "features.json")["columns"] + EXTRA_COLS
    checked(len(set(columns)) == 173 and wide.shape[1] == 173, "factor names")
    counts = split_counts(folder, columns)
    for k in ["base", "quality", "leader"]:
        np.testing.assert_allclose(
            z[k].to_numpy(), extra.loc[ids, k].to_numpy(), atol=1e-12, rtol=0
        )
    x = np.column_stack((wide[ids], z[SCORE_NAMES].to_numpy()))
    z["outcome"] = labels.loc[ids, "gain"].to_numpy()
    checked(
        (labels.loc[ids, "rank_end"].to_numpy() == z.t.to_numpy() + 21).all(), "horizon"
    )
    z["end"] = z.t.add(21).map(dict(enumerate(m.days)))
    checked(z.loc[z.outcome.notna(), "end"].le("2024-12-31").all(), "date limit")
    return z, x, columns + SCORE_NAMES, counts, research["rank_ic"]["gain"]


def corr(a, b):
    den = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    return np.divide(
        (a * b).sum(axis=0), den, where=den > 0, out=np.full_like(den, np.nan)
    )


def one_week(x, y, industries):
    """Equal-weight ranks with average ties. Each column has its own paired sample."""
    ok = np.isfinite(x) & np.isfinite(y[:, None])
    n = ok.sum(axis=0)
    xr = rankdata(np.where(ok, x, np.nan), axis=0, nan_policy="omit")
    yr = rankdata(np.where(ok, y[:, None], np.nan), axis=0, nan_policy="omit")
    a = np.where(ok, xr - (n + 1) / 2, 0.0)
    b = np.where(ok, yr - (n + 1) / 2, 0.0)
    ic = corr(a, b)
    # Project both ranks on point-in-time industry dummies. A one-stock
    # industry has zero residual on both sides and cannot create a signal.
    _, sector = np.unique(industries, return_inverse=True)

    def sums(v):
        result = np.zeros((sector.max() + 1, v.shape[1]))
        np.add.at(result, sector, v)
        return result

    size = np.maximum(sums(ok), 1)

    def residual(v):
        return v - ok * (sums(v) / size)[sector]

    adjusted = corr(residual(a), residual(b))

    def avg(mask):
        return np.divide(
            np.where(mask, y[:, None], 0.0).sum(axis=0),
            mask.sum(axis=0),
            out=np.full(x.shape[1], np.nan),
            where=mask.any(axis=0),
        )

    # Midpoint percentile avoids arbitrarily breaking ties by ticker.
    low = avg(xr - 0.5 < 0.2 * n)
    high = avg(xr - 0.5 > 0.8 * n)
    return np.stack((ic, adjusted, low, high, avg(ok), n))


def measure(z, x, names, expected):
    spans, stats = [], []
    for _, week in z.loc[z.outcome.notna()].groupby("t", sort=True):
        spans.append((week.execute.iloc[0], week.end.iloc[0], len(week)))
        stats.append(
            one_week(x[week.index], week.outcome.to_numpy(), week.industry.to_numpy())
        )
    frame = pd.DataFrame(spans, columns=["entry", "end", "n"])
    raw, adj, low, high, all_names, n = (
        pd.DataFrame(v, columns=names) for v in np.stack(stats, axis=1)
    )
    # A separate implementation of weekly IC is archived with the seven scores.
    for k, info in expected.items():
        checked(raw[k].count() == info["weeks"], "weeks")
        np.testing.assert_allclose(
            [raw[k].mean(), (raw[k] > 0).mean()],
            [info["mean"], info["positive"]],
            rtol=0,
            atol=1e-12,
        )
    return frame, raw, adj, low, high, all_names, n


def simultaneous(raw, block, draws=5000, seed=20261215):
    """Centered circular moving-block bootstrap with a shared maximum over inputs."""
    z = np.asarray(raw)
    checked(np.isfinite(z).all(), "incomplete weekly IC")
    size = len(z)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, size, (draws, -(-size // block), 1))
    ids = ((starts + np.arange(block)) % size).reshape(draws, -1)
    weights = np.array([np.bincount(row[:size], minlength=size) for row in ids]) / size
    mean = z.mean(axis=0)
    boot = weights @ (z - mean)
    se = boot.std(axis=0, ddof=1)
    checked((se > 0).all(), "constant IC series")
    limit = np.quantile(np.abs(boot / se).max(axis=1), 0.95)
    return mean - limit * se, mean + limit * se


FIXED = {
    "KMID": "当日实体相对开盘价的有符号长度",
    "KLEN": "当日高低价差除以开盘价",
    "KMID2": "收盘与开盘价差占当日振幅的比例",
    "KUP": "上影线除以开盘价",
    "KUP2": "上影线占当日振幅的比例",
    "KLOW": "下影线除以开盘价",
    "KLOW2": "下影线占当日振幅的比例",
    "KSFT": "收盘价相对高低中点的两倍差值除以开盘价",
    "KSFT2": "收盘价相对高低中点的两倍差值除以振幅",
    "OPEN0": "开盘价除以收盘价",
    "HIGH0": "最高价除以收盘价",
    "LOW0": "最低价除以收盘价",
    "VWAP0": "成交量加权均价除以收盘价",
    "ep": "盈利收益率，滚动市盈率的倒数",
    "bp": "账面价值比，市净率的倒数",
    "sp": "销售收入与市值之比，滚动市销率的倒数",
    "cfp": "现金净流量与市值之比，滚动市现率的倒数",
    "quality_proxy": "市净率除以滚动市盈率，粗略反映盈利能力",
    "turn_20": "20 日平均换手率",
    "turn_ratio": "5 日平均换手率除以 60 日平均换手率",
    "low_side": "60 日负收益的下行波动，正收益按零计",
    "near_high": "收盘价除以近 120 日最高收盘价",
    "trend": "收盘价相对 60 日均价的偏离",
    "medium": "120 日前至 20 日前的涨跌幅",
    "strength": "60 日涨跌幅",
    "reversal": "5 日前收盘价除以当日收盘价再减一",
    "risk": "60 日日收益率的标准差",
    "ret_120": "120 日涨跌幅",
    "base": "低波动与中期趋势",
    "leader": "强势股",
    "price": "纯价量模型",
    "rich": "增强选股模型",
    "tail": "上行与下行事件模型",
    "quality": "盈利质量组合",
    "fusion": "多信号组合",
}
ROLLING = {
    "ROC": "期初价除以当前收盘价",
    "MA": "均价除以当前收盘价",
    "STD": "收盘价标准差除以当前收盘价",
    "BETA": "收盘价对时间的回归斜率除以当前收盘价",
    "RSQR": "收盘价线性趋势的拟合优度",
    "RESI": "当前收盘价相对趋势线的残差除以当前收盘价",
    "MAX": "区间最高价除以当前收盘价",
    "MIN": "区间最低价除以当前收盘价",
    "QTLU": "收盘价的 80% 分位数除以当前收盘价",
    "QTLD": "收盘价的 20% 分位数除以当前收盘价",
    "RANK": "当前收盘价的历史分位",
    "RSV": "当前收盘价在高低价区间中的位置",
    "IMAX": "最高价出现时点在窗口中的相对位置",
    "IMIN": "最低价出现时点在窗口中的相对位置",
    "IMXD": "最高价与最低价出现时点的相对位置之差",
    "CORR": "收盘价与成交量对数的相关性",
    "CORD": "日涨跌幅与成交量变化的相关性",
    "CNTP": "上涨天数占比",
    "CNTN": "下跌天数占比",
    "CNTD": "上涨天数占比减下跌天数占比",
    "SUMP": "累计涨价额占全部绝对变动的比例",
    "SUMN": "累计跌价额占全部绝对变动的比例",
    "SUMD": "价格净变化占全部绝对变动的比例",
    "VMA": "均量除以当前成交量",
    "VSTD": "成交量标准差除以当前成交量",
    "WVMA": "绝对涨跌幅乘成交量的变异系数",
    "VSUMP": "放量部分占成交量全部绝对变动的比例",
    "VSUMN": "缩量部分占成交量全部绝对变动的比例",
    "VSUMD": "成交量净变化占全部绝对变动的比例",
}


def explain(name):
    if name in FIXED:
        return FIXED[name]
    stem, days = re.fullmatch(r"([A-Z]+)(\d+)", name).groups()
    return f"{days} 日{ROLLING[stem]}"


def table(f, raw, adj, lo, hi, base, n, counts):
    yearly = raw.groupby(f.entry.str[:4]).mean().T
    out = pd.DataFrame(index=raw.columns)
    out.index.name = "指标"
    out["组别"] = ["Alpha158"] * 158 + ["扩展项"] * 15 + ["组合评分"] * len(SCORE_NAMES)
    out["含义"] = [explain(k) for k in raw]
    out["有效周"] = raw.count()
    out["样本覆盖率"] = n.sum() / f.n.sum()
    out["平均RankIC"] = raw.mean()
    out["2017至2020"] = raw[f.end < "2021-01-01"].mean()
    out["2021至2024"] = raw[f.entry >= "2021-01-01"].mean()
    out["剔除行业均值后"] = adj.mean()
    out["负相关年份数"] = (yearly < 0).sum(axis=1)
    out["低组和高组均有效的周数"] = (lo - hi).count()
    mask = lo.notna() & hi.notna()
    out["低组20日平均收益"] = lo.where(mask).mean()
    out["同口径候选池20日平均收益"] = base.where(mask).mean()
    out["高组20日平均收益"] = hi.where(mask).mean()
    out["低减高_百分点"] = (lo - hi).mean() * 100
    out["低组跑赢高组的周占比"] = ((lo > hi) & mask).sum() / mask.sum()
    for col, label in zip(counts, ["纯价量", "增强", "上行下行"], strict=True):
        out[label + "模型使用次数_共102次"] = counts[col].astype("Int64")
    flags = []
    for block in (8, 13, 26):
        lower, upper = simultaneous(raw[counts.index], block)
        out.loc[counts.index, f"{block}周分块_同时下界"] = lower
        out.loc[counts.index, f"{block}周分块_同时上界"] = upper
        flags.append((lower > 0) | (upper < 0))
    out.loc[counts.index, "三种分块都不跨零"] = np.where(
        np.all(flags, axis=0), "是", "否"
    )
    out = out.join(yearly.add_prefix("年均RankIC_"))
    return out


def export(stats, counts, folder=ROOT / "reports"):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    f, raw, *_ = stats
    out = table(*stats, counts)
    out.to_csv(folder / "factor_inputs.csv", encoding="utf-8-sig", float_format="%.10g")
    pd.concat([f, raw], axis=1).to_csv(
        folder / "factor_ic.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.10g",
    )
    hits = out.index[out["三种分块都不跨零"].eq("是")].tolist()
    items = hits + [
        k
        for k in ["risk", "low_side", "medium", "strength", "ep", "quality_proxy"]
        if k not in hits
    ]
    lines = []
    for key in items + SCORE_NAMES:
        v = out.loc[key]
        lines.append(
            f"| {key} | {v['含义']} | {v['平均RankIC']:+.4f} | {v['2017至2020']:+.4f} | {v['2021至2024']:+.4f} | {v['剔除行业均值后']:+.4f} | {v['低减高_百分点']:+.2f} |"
        )
    body = "\n".join(lines)
    note = rf"""# 选股因子核对 · 沪深 300 历史成分

[173 个模型输入及 7 个评分的完整明细](factor_inputs.csv) · [每周相关性](factor_ic.csv) · [原组合账户](growth.md) · [行业轮动](rotation.md) · [市场环境](regime.md) · [公告质量](../QUALITY.md)

这次回看二期已用过的开发数据。2017 至 2024 年共 408 个周信号，{len(f)} 个已走完随后 20 个交易日，合计 {f.n.sum():,} 条可观察股票记录，同一公司会重复出现。结果用于找线索，尚未扣费。这里没有改动原模型或交易账户。

## 值得再检验的线索与限制

1. **量价相关性**　CORR 比较每天的价格与成交量，CORD 比较每天的涨跌幅与成交量变化。数值较低的一端随后 20 日平均表现更好。两类有相近窗口，不能把相同信息重复算成多次发现。
2. **低换手**　换手率较低的股票随后排名往往靠前。这个方向在 2019、2020 年曾反过来。低换手无法证明持续买入。
3. **原有组合要看实际账户**　多信号组合的平均排名相关性高于纯价量组合，二者的八年模拟年化分别为 5.06% 和 13.84%。两组持股数和仓位规则不同，无法把收益差只归因于模型。下轮应在相同仓位、费用、成交规则下逐组删掉一类输入，再看净收益和风险。

## 怎样看表

每周按这一项把股票排队，再和未来 20 日的收益名次比较。秩相关（Rank IC）接近零说明排序关系弱，负号表示数值较低的股票后来通常排得更靠前。它不是收益率。最后一列是低值约 20% 的股票减去高值约 20% 的股票的平均收益差，单位是百分点。单因子和组合分都按原方向显示。

同时比较 173 项后，{len(hits)} 项在三种分块下的历史区间都没有跨过零。下表先列这些输入，再列部分常见因子，以及 7 个原有评分。完整清单还包括各年数值、样本覆盖、低高组和同口径股票池平均回报、模型实际用过该列的次数。

| 输入或评分 | 含义 | 全期 | 前四年 | 后四年 | 去行业均值后 | 低减高 |
|---|---|---:|---:|---:|---:|---:|
{body}

## 还有哪些信号

- [价量](../features.py)包含 9 个蜡烛形态、4 个价比及 29 个统计量的 5、10、20、30、60 日版本。CORR 使用收盘价与 log(1 + 调整后成交量)，CORD 使用日收益和 log(1 + 当日量 / 前日量)。使用相关系数本身，低值包含负相关。
- [15 个扩展项](../growth/model.py)含 5 个估值及盈利能力代理、2 个换手指标、8 个趋势与风险指标。估值滞后 20 个交易日，仍可能含后续修订。额外列先按周排名。三个模型各有 102 次滚动拟合。记录实际被树分裂使用过的拟合数，频次不能代表赚钱能力。
- [环境](../regime/plan.json)包括大盘相对 120 日均线、20 日涨跌与波动、60 日回撤和站上均线的股票比例。[行业](../rotation/plan.json)比较同行近 20 日和此前 40 日的涨跌及行业广度。两者原先单独做过仓位或行业对照。
- [公告](../quality/design.json)另看利润预告相对机构或统计预期的差、增长来源与可持续性。统计口径超预期组 20 日未扣费平均超额为 +0.42%，加 AI 筛选后为 +0.23%。不能把读懂公告当作已经预测了股价。

## 核对口径

- 复用二期周股票池和 20 日标签，信号后下一开盘至第 21 个交易日开盘，按原调整价格链计算，两端须有有效开盘报价，未排除涨跌停、未模拟下单。按列排除缺失，按归档浮点值判定并列，平局取平均秩。分组使用（秩 − 0.5）÷ 有效股票数，严格小于 0.2 或大于 0.8。并列较多时可能没有两端组，收益只统计两组同时有效的周。按周等权，持有期相互重叠，不能累加或简单年化。
- 以入场年归类。前后四年对照剔除跨越 2020 年底的窗口，每段 200 个信号。行业检查对当周两列排名分别减去当时同行平均排名后再算相关性，未控制全部其他风险。前后两段均已看过。
- 按 8、13、26 个连续信号周分别循环分块，每次同步重抽全部 173 项，各 5,000 次。对中心化的重抽均值按列用重抽标准差缩放，取每次绝对最大值的 95% 分位，构造近似同时区间。只针对这批输入的全期平均秩相关。分块长度的交叉检查属于事后探索，不能覆盖此前所有研究或证明独立盈利。七种组合评分仅作对照，无此区间。
- 按原始输入逐项核对，重新构造的标签与归档逐项相同，七个评分的平均秩相关和正相关周占比与二期原报告相符。运行 \`.venv/bin/python -s factor_review.py\` 重建。用 \`--verify\` 在临时目录重算并逐字节对比。
"""
    (folder / "factor_review.md").write_text(note, encoding="utf-8")
    print("通过三种分块的单项", hits, "有效周", len(f), "逐股观测", int(f.n.sum()))


if __name__ == "__main__":
    import argparse
    from tempfile import TemporaryDirectory

    from signals import setup_openmp

    setup_openmp()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    z, x, names, counts, expected = read_data()
    stats = measure(z, x, names, expected)
    if args.verify:
        with TemporaryDirectory() as tmp:
            export(stats, counts, tmp)
            for path in Path(tmp).iterdir():
                checked(
                    path.read_bytes() == (ROOT / "reports" / path.name).read_bytes(),
                    path.name,
                )
    else:
        export(stats, counts)
