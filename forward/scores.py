"""Score an observed CSI 300 close without retraining, executing or fabricating labels.

The deployed pair of boosters is pinned to the last reviewed phase-six fit. This
module only consumes daily observations. No intraday marks or orders enter it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import itertools
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from features import CONFIG, Panel, blocks
from flow import OUT, PLAN
from flow.features import KINDS, VALUE, observed_context
from flow.learn import CREDIT, KEYS, matrix
from flow.pressure import from_panel
from growth.design import load
from growth.inputs import VALUES
from growth.model import extras
from ingest import DATA, ROOT, sha
from reconcile import checked
from regime import RULES
from rotation import PLAN as ROTATION
from universe import calendar, fingerprint

FIT = "2026-12-11"
INDEX = "sh.000300"
ARMS = ("price", "combined")
PRICES = ["open", "high", "low", "close", "preclose"]


def _models(day):
    """Reject drift of the two fitted artifacts or their input definitions."""
    from flow.archive import score_inputs

    records = load(OUT / "completed.json")["files"]
    fits = OUT / "fits.json"
    checked(sha(fits) == records["fits.json"], "第六期拟合记录发生变化")
    trained = load(fits)
    checked(
        trained["inputs"] == score_inputs()
        and sha(CONFIG)
        == load(ROOT / "artifacts/frozen.json")["logic"]["experiment.json"],
        "选股规则、特征或训练环境变更",
    )
    models = {}
    for arm in ARMS:
        matches = [m for m in trained["models"] if m["arm"] == arm and m["from"] == FIT]
        checked(len(matches) == 1, "缺少已锁定的模型 " + arm)
        item = matches[0]
        path = OUT / "models" / f"{arm}-{FIT}.txt"
        checked(
            item["last_label"] <= FIT <= day
            and item["model"] == path.name
            and item["sha256"] == sha(path),
            "模型时点或文件不一致 " + arm,
        )
        models[arm] = item
    return models


def _validate(day, bars, members, meta):
    """Do not silently turn a hole in the panel into a suspension or another signal date."""
    checked(
        {"code", "name", "industry"} <= set(members.columns)
        and {
            "date",
            "code",
            "volume",
            "amount",
            "tradestatus",
            "isST",
            *PRICES,
            *VALUES,
        }
        <= set(bars.columns)
        and {"days", "day", "first", "last", "membership_day", "industry_day"}
        <= set(meta),
        "成分名单、日线或元数据缺少必要字段",
    )
    days = list(meta["days"])
    checked(
        FIT <= day == meta["day"] == meta["last"]
        and meta["membership_day"] <= day
        and meta["industry_day"] < day
        and all(
            date.fromisoformat(meta[k]).isoformat() == meta[k]
            for k in ("membership_day", "industry_day")
        )
        and len(days) >= 121
        and days == sorted(set(days))
        and days[-1] == day
        and days[0] == meta["first"]
        and all(date.fromisoformat(d).isoformat() == d for d in days)
        and all(date.fromisoformat(d).weekday() < 5 for d in days),
        "行情、名单或行业日期不在观察范围",
    )
    if "units" in meta:
        expected = {
            "stock": "fen",
            "index": "0.01 points",
            "volume": "shares",
            "amount": "yuan",
            "turn": "percent",
        }
        checked(
            all(meta["units"].get(k) == unit for k, unit in expected.items()),
            "日线计量单位不一致",
        )
    checked(
        meta.get("adjustment", "3") == "3" and meta.get("rows", len(bars)) == len(bars),
        "输入必须为完整未复权行情",
    )
    known = calendar()
    checked(
        [d for d in days if d <= known[-1]]
        == [d for d in known if days[0] <= d <= day],
        "历史交易日历有缺口",
    )
    checked(
        members.columns.is_unique
        and len(members) == members.code.nunique() == 300
        and members.code.str.fullmatch(r"(sh\.6|sz\.[03])\d{5}").all()
        and members.name.fillna("").str.strip().str.len().gt(0).all()
        and members.industry.fillna("").str.fullmatch(r"[A-Z]\d{2}.+").all(),
        "沪深 300 名单或行业分类异常",
    )
    checked(
        bars.columns.is_unique
        and not bars.duplicated(["code", "date"]).any()
        and set(bars.code) == set(members.code) | {INDEX}
        and set(bars.date) == set(days)
        and set(bars.loc[bars.date == day, "code"]) == set(bars.code),
        "日线重复、缺失、越界或与成分名单不符",
    )
    if "roster_sha256" in meta:
        checked(meta["roster_sha256"] == fingerprint(members.code), "成分名单指纹变化")
    ordered = bars.sort_values(["code", "date"], ignore_index=True)
    index = ordered[ordered.code.eq(INDEX)].set_index("date").close
    stocks = ordered[~ordered.code.eq(INDEX)].copy()
    checked(
        index.index.tolist() == days
        and np.isfinite(index).all()
        and (index > 0).all()
        and index.eq(index.round()).all(),
        "指数收盘记录无效",
    )
    span = stocks.groupby("code").date.agg(["min", "count"])
    checked(
        (
            span["min"].map(dict(zip(days, range(len(days)), strict=True)))
            + span["count"]
            == len(days)
        ).all(),
        "个股历史中途缺失，不能当作停牌",
    )
    if "short_history" in meta:
        counts = span["count"]
        checked(
            counts[counts.lt(len(days))].to_dict() == meta["short_history"],
            "个股历史长度与上市日期不符",
        )
    px = stocks[PRICES].to_numpy(dtype=float)
    amounts = stocks[["volume", "amount"]].to_numpy(dtype=float)
    checked(
        np.isfinite(px).all()
        and (px == np.round(px)).all()
        and (px > 0).all()
        and (px <= np.iinfo(np.int32).max).all()
        and (stocks.high >= stocks[["open", "close"]].max(axis=1)).all()
        and (stocks.low <= stocks[["open", "close"]].min(axis=1)).all()
        and stocks[["tradestatus", "isST"]].isin([True, False]).all().all()
        and np.isfinite(amounts).all()
        and (amounts >= 0).all()
        and (amounts[:, 0] == np.floor(amounts[:, 0])).all()
        and (amounts[stocks.tradestatus.to_numpy(dtype=bool)] > 0).all(),
        "价格分值、成交量额或交易状态无效",
    )
    stocks[["tradestatus", "isST"]] = stocks[["tradestatus", "isST"]].astype(bool)
    checked(
        not np.isinf(stocks[VALUES].to_numpy(dtype=float)).any()
        and stocks.turn.dropna().ge(0).all(),
        "换手或估值数值无效",
    )
    return days, index.astype("int64"), stocks


def _context(days, index, stocks, members, industry_day):
    # Keep the original causal adjustment anchor. Restarting cumprod at 1
    # when refreshing a shorter daily file can change log-volume correlations
    # and even the side of a decision-tree split. The prefix strictly predates
    # the incoming panel and cannot supply any of its 121 scoring sessions.
    archive = DATA / "all/bars.parquet"
    checked(
        sha(archive)
        == load(DATA / "all/manifest.json")["outputs"]["data/all/bars.parquet"],
        "历史复权起点资料有变化",
    )
    prefix = pd.read_parquet(archive, filters=[("date", "<", days[0])])
    prefix = prefix[prefix.code.isin(stocks.loc[stocks.date.eq(days[0]), "code"])]
    if not prefix.empty:
        first = prefix.date.min()
        older = [d for d in calendar() if first <= d < days[0]]
        days = older + days
        daily = pd.concat(
            [prefix, stocks[[c for c in prefix if c in stocks]]], ignore_index=True
        )
    else:
        daily = stocks
    panel = Panel(daily, days)
    codes = sorted(members.code.tolist())
    sectors = members.set_index("code").industry.to_dict()
    return SimpleNamespace(
        panel=panel,
        stocks=stocks,
        days=days,
        cfg=load(CONFIG),
        universe=SimpleNamespace(members=lambda *_: codes),
        sectors={industry_day: sectors},
        index=pd.DataFrame({"000300": index / 100}),
    )


def _valuations(p, stocks, features, lag):
    t = stocks.date.map(p.t).to_numpy()
    j = stocks.code.map(p.j).to_numpy()
    panels = {}
    for field in VALUES:
        a = np.full(p.c.shape, np.nan)
        a[t, j] = stocks[field].where(stocks.tradestatus).to_numpy()
        panels[field] = a
    row = extras(p, features, panels, lag)
    s = panels["psTTM"][features.t.to_numpy() - lag, features.j.to_numpy()]
    row["margin_proxy"] = np.where(s > 0, s * row.ep.to_numpy(), np.nan)
    row["value_date"] = p.days[-lag - 1]
    checked(
        np.isfinite(row.turn_20).all()
        and all(np.isfinite(row[k]).any() for k in VALUE),
        "换手或滞后基本面资料缺失，无法核对综合模型",
    )
    return row[VALUE + ["turn_20", "turn_ratio", "value_date", "base"]].rename(
        columns={"base": "defensive"}
    )


def _features(m, names):
    p = m.panel
    t = len(m.days) - 1
    day = m.days[t]
    ids = p.eligible(t, p.codes, m.cfg)
    checked(len(ids) >= 200, "可评分股票过少")
    cfg = load(PLAN)
    x = blocks(p, np.full(len(ids), t, dtype="int32"), ids)
    columns = load(DATA / "dev/features.json")["columns"]
    checked(
        list(x.columns[2:-3]) == columns and len(columns) == 158,
        "价量特征或顺序发生变化",
    )
    table = x[["t", "j"]].copy()
    table["code"] = p.codes[ids]
    table["signal"] = day
    table["name"] = table.code.map(names)
    table["industry"] = table.code.map(m.sectors[max(m.sectors)])
    table["close"] = p.c[t, ids].astype("int64")
    table["adv20"] = p.adv[t, ids]
    table["active60"] = p.active[t - 59 : t + 1, ids].sum(axis=0)
    table = pd.concat(
        [
            table,
            from_panel(p, table),
            _valuations(p, m.stocks, x, cfg["learner"]["valuation_lag"]),
            observed_context(m, day, table, load(ROTATION), load(RULES)),
        ],
        axis=1,
    )
    data = {"technical": x[columns]}
    for k, fields in KINDS.items():
        data[k] = (
            table[fields] if k == "market" else table[fields].rank(pct=True)
        ).astype("float32")
    table[["CORR20", "CORD30"]] = x[["CORR20", "CORD30"]]
    return table.drop(columns=["t", "j"]), data


def _infer(arrays):
    import lightgbm as lgb

    output = {}
    for arm in ARMS:
        model = lgb.Booster(model_file=str(OUT / "models" / f"{arm}-{FIT}.txt"))
        checked(model.num_feature() == arrays[arm].shape[1], "推断列数错误")
        output[arm] = model.predict(arrays[arm], num_threads=2)
        if arm == "combined":
            output["shap"] = model.predict(
                arrays[arm], num_threads=2, pred_contrib=True
            )
    return output


def _worker():
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as x:
        np.savez(sys.stdout.buffer, **_infer(x))


def _native(arrays):
    """If needed, boot OpenMP in a child, never restart a live paper server."""
    inherited = os.environ.get("DYLD_LIBRARY_PATH", "")
    if sys.platform == "darwin" and not any(
        (Path(folder) / "libomp.dylib").is_file()
        for folder in inherited.split(os.pathsep)
        if folder
    ):
        spec = importlib.util.find_spec("sklearn")
        if spec and spec.origin:
            folder = Path(spec.origin).parent / ".dylibs"
            if (folder / "libomp.dylib").is_file():
                payload = io.BytesIO()
                np.savez(payload, **arrays)
                result = subprocess.run(
                    [
                        sys.executable,
                        "-s",
                        "-c",
                        "from forward.scores import _worker; _worker()",
                    ],
                    cwd=ROOT,
                    env=dict(
                        os.environ,
                        DYLD_LIBRARY_PATH=os.pathsep.join(
                            filter(None, (str(folder), inherited))
                        ),
                    ),
                    input=payload.getvalue(),
                    capture_output=True,
                    check=True,
                    timeout=60,
                )
                with np.load(io.BytesIO(result.stdout), allow_pickle=False) as y:
                    return {k: y[k] for k in y.files}
    return _infer(arrays)


def _predict(models, table, data):
    arrays = {}
    plan = load(PLAN)
    for arm, item in models.items():
        x, cols = matrix(data, plan["blocks"][arm])
        checked(
            hashlib.sha256(json.dumps(cols).encode()).hexdigest()
            == item["columns_sha256"]
            and item["width"] == x.shape[1]
            and not np.isinf(x).any(),
            "模型列或数值发生变化 " + arm,
        )
        arrays[arm] = x
    result = _native(arrays)
    for arm in ARMS:
        table[arm] = result[arm]
    ends = np.cumsum([0] + [data[k].shape[1] for k in KEYS])
    shap = result["shap"]
    parts = np.column_stack(
        [shap[:, lo:hi].sum(axis=1) for lo, hi in itertools.pairwise(ends)]
        + [shap[:, -1]]
    )
    checked(
        np.isfinite(parts).all()
        and np.allclose(parts.sum(axis=1), table.combined, atol=1e-10, rtol=0)
        and np.isfinite(table[["price", "combined", "defensive"]].to_numpy()).all(),
        "模型输出或解释值不可用",
    )
    table[CREDIT + ["bias"]] = parts
    for col in CREDIT:
        table["rel_" + col] = table[col] - table[col].mean()
    for key in (*ARMS, "defensive"):
        table[key + "_rank"] = (
            table[key].rank(method="min", ascending=False).astype("int64")
        )
        table[key + "_score"] = (table[key].rank() - 1) / (len(table) - 1) * 100
    table["fit"] = FIT


def score(day: str, bars: pd.DataFrame, members: pd.DataFrame, meta: dict):
    """Return eligible scores and a JSON-safe audit summary for a completed daily snapshot."""
    days, index, stocks = _validate(day, bars, members, meta)
    models = _models(day)
    m = _context(days, index, stocks, members, meta["industry_day"])
    table, inputs = _features(m, members.set_index("code").name)
    _predict(models, table, inputs)
    excluded = sorted(set(members.code) - set(table.code))
    row = table.iloc[0]
    index_ma120 = float(index.tail(120).mean())
    info = {
        "day": day,
        "fit": FIT,
        "last_label": max(v["last_label"] for v in models.values()),
        "regime": row.state,
        "index_above_ma120": bool(index.iloc[-1] >= index_ma120),
        "index_close": int(index.iloc[-1]),
        "index_ma120": index_ma120,
        "breadth": float(row.breadth),
        "gap": float(row.gap),
        "change": float(row.change),
        "vol": float(row.vol),
        "drop": float(row["drop"]),
        "industry_day": meta["industry_day"],
        "membership_day": meta["membership_day"],
        "value_date": row.value_date,
        "eligible": len(table),
        "excluded": excluded,
        "strong": int(table.label.eq(1).sum()),
        "weak": int(table.label.eq(-1).sum()),
        "models": {
            arm: {
                k: m[k]
                for k in ("model", "width", "sha256", "columns_sha256", "last_label")
            }
            for arm, m in models.items()
        },
        "notes": [
            "模型沿用第六期已封存的权重，不使用新收益重新训练。",
            "估值滞后 20 个交易日，历史估值可能被修订。行业从研究期的季度快照改用信号日前可见的最新分类，样本不足的行业可比值保留缺失。",
            "量价偏强只能描述价格与成交额的关系，不能确认净流入。评分是横截面排序，不能当作上涨概率。",
        ],
    }
    return table, info
