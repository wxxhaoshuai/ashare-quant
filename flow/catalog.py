"""Actual splits, not inferred importance. Supplementary one-factor checks."""

import hashlib
import json

import numpy as np
import pandas as pd

from factor_review import one_week, simultaneous
from features import blocks
from flow.features import KINDS, MARKET
from flow.residual import FIELDS
from growth.design import load
from ingest import DATA
from reconcile import checked

EXTRA = {
    "close5": "5 日成交额加权收盘位置，从最低到最高为 −1 到 1",
    "close20": "20 日成交额加权收盘位置，从最低到最高为 −1 到 1",
    "up5": "5 日上涨日成交额减下跌日成交额，占总成交额的比例",
    "up20": "20 日上涨日成交额减下跌日成交额，占总成交额的比例",
    "segments": "四段中量价同强的段数减同弱的段数，再除以 4",
    "agreement": "收盘位置与涨跌同为正的天数减同为负的天数，除以有效日数",
    "volume_ratio": "近 5 日有效日均成交额除以前 15 日有效日均成交额",
    "margin_proxy": "市销率为正时，市销率除以市盈率，粗略反映利润率",
    "peer": "剔除自身后的同行强度分",
    "relative": "个股近 20 日涨跌减去其他同行的同期涨跌中位数",
    "gap": "大盘相对 120 日均线的偏离",
    "change": "大盘近 20 日涨跌",
    "breadth": "当日合格成分股中站在 60 日均线上方的比例",
    "drop": "大盘距 60 日高点的回撤",
    "vol": "大盘近 20 日收益的年化波动",
    "state_no": "市场偏强 1、震荡 0、偏弱 −1、急跌或深回撤 −2",
}
USE = "综合模型使用次数_共128次"
CURRENT = "最新综合模型分裂次数"


def actual_inputs(root, original, names):
    technical = load(DATA / "dev/features.json")["columns"]
    definitions = {
        **dict(zip(original["指标"], original["含义"], strict=True)),
        **EXTRA,
    }
    ordered = {"technical": technical, **KINDS}
    rows = [(k, v) for k, fields in ordered.items() for v in fields]
    ids = [v for _, v in rows]
    key = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    checked(
        len(set(ids)) == len(ids) == 181 and set(ids) <= definitions.keys(),
        "输入名称错位",
    )
    fits = [v for v in load(root / "fits.json")["models"] if v["arm"] == "combined"]
    checked(
        len(fits) == 128
        and [v["from"] for v in fits] == sorted({v["from"] for v in fits}),
        "综合模型拟合数或顺序错误",
    )
    hist = []
    for info in fits:
        checked(
            info["columns_sha256"] == key and info["width"] == len(ids),
            "特征顺序指纹异常",
        )
        lines = (root / "models" / info["model"]).read_text().splitlines()
        checked(
            "feature_names=" + " ".join("Column_" + str(j) for j in range(len(ids)))
            in lines,
            "树模型列名异常",
        )
        found = [
            int(v)
            for row in lines
            if row.startswith("split_feature=")
            for v in row.partition("=")[2].split()
        ]
        checked(found and min(found) >= 0 and max(found) < len(ids), "树分裂列越界")
        hist.append(np.bincount(found, minlength=len(ids)))
    hist = np.asarray(hist)
    frame = pd.DataFrame(
        {
            "指标": ids,
            "类别": [names[k] for k, _ in rows],
            "含义": [definitions[c] for c in ids],
            "处理方式": [
                "原特征值"
                if k == "technical"
                else "当周共同值"
                if k == "market"
                else "当周截面百分位"
                for k, _ in rows
            ],
            "估值滞后交易日": [20 if k == "value" else None for k, _ in rows],
            USE: (hist > 0).sum(axis=0),
            CURRENT: hist[-1],
            "128次累计分裂次数": hist.sum(axis=0),
        }
    )
    return frame


def coefficients(root):
    params = load(root / "residual/coefficients.json")
    checked(params["basis"] == FIELDS and len(params["fits"]) == 256, "修正模型未对齐")
    columns = [*FIELDS, *["breadth_x_" + k for k in FIELDS]]
    rows = []
    for item in params["fits"]:
        w = item["coefficients"]
        checked(
            len(w) == (17 if item["arm"] == "residual" else 34)
            and np.isfinite(w).all(),
            "修正系数列数或数值变化",
        )
        rows.append(
            {
                **{k: v for k, v in item.items() if k != "coefficients"},
                **dict(zip(columns[: len(w)], w, strict=True)),
            }
        )
    return pd.DataFrame(rows)


def tech_followup(m, sub, keep, sample):
    if sample == "dev":
        old = pd.read_parquet(DATA / "dev/features.parquet", columns=["t", "j", *keep])
        return sub[["t", "j"]].merge(
            old, how="left", sort=False, validate="one_to_one"
        )[keep]
    chunks = []
    for i in range(0, len(sub), 4096):
        block = sub.iloc[i : i + 4096]
        chunks.append(blocks(m.panel, block.t.to_numpy(), block.j.to_numpy())[keep])
    return pd.concat(chunks, ignore_index=True)


def followup(m, z, factors):
    """Inspect the eight prior leads and all additional stock-level inputs together."""
    selected = factors.loc[factors["三种分块都不跨零"].eq("是"), "指标"].tolist()
    tech = [k for k in selected if k not in FIELDS]
    names = [*tech, *FIELDS]
    checked(
        len(selected) == 8
        and len(names) == len(set(names)) == 24
        and not set(names) & set(MARKET),
        "跟踪范围变化",
    )
    rows = pd.DataFrame(
        {"指标": names, "原八项": ["是" if k in selected else "否" for k in names]}
    )
    weeks = []
    for sample in ("dev", "recent"):
        g = z.loc[(z["sample"] == sample) & z.gain.notna()].reset_index(drop=True)
        raw = tech_followup(m, g, tech, sample)
        for col in ("CORR20", "CORD30"):
            np.testing.assert_allclose(
                raw[col], g[col], atol=1e-7, rtol=0, equal_nan=True
            )
        ranked = g.groupby("t", sort=False)[FIELDS].rank(pct=True).astype("float32")
        mat = pd.concat([raw, ranked], axis=1)[names].to_numpy()
        part = []
        days = []
        for _, week in g.groupby("t", sort=True):
            part.append(
                one_week(
                    mat[week.index], week.gain.to_numpy(), week.industry.to_numpy()
                )
            )
            days.append(week.signal.iloc[0])
        ic, neutral, lower, upper, _pool, n = np.stack(part, axis=1)
        frame = pd.DataFrame(ic, columns=names)
        weeks.append(frame.assign(sample=sample, signal=days))
        checked(
            np.isfinite(ic).all() and len(days) == (404 if sample == "dev" else 96),
            "因子周缺失",
        )
        title = "开发期" if sample == "dev" else "近期"
        rows[title + "有效周"] = len(days)
        rows[title + "秩相关"] = ic.mean(axis=0)
        rows[title + "去行业均值后"] = np.nanmean(neutral, axis=0)
        rows[title + "低减高_百分点"] = np.nanmean(lower - upper, axis=0) * 100
        rows[title + "可比记录数"] = n.sum(axis=0)
        bands = []
        for width in (8, 13, 26):
            left, right = simultaneous(ic, width)
            rows[f"{title}{width}周同时下界"] = left
            rows[f"{title}{width}周同时上界"] = right
            bands.append((left > 0) | (right < 0))
        rows[title + "三种分块均未跨零"] = np.where(np.all(bands, axis=0), "是", "否")
    np.testing.assert_allclose(
        rows.set_index("指标").loc[selected, "开发期秩相关"],
        factors.set_index("指标").loc[selected, "平均RankIC"],
        atol=1e-10,
        rtol=0,
    )
    return rows, pd.concat(weeks, ignore_index=True)[["sample", "signal", *names]]
