"""日内量价研究。只取上期已通过核验的信号日，最早在当日收盘后可算。

方向沿用上期口径，首根相对该根开盘，其余相对上一根收盘（含午间），
平盘为零。成交额按价格变化分组，不能识别交易者、主动买卖或净流入。
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from alpha import minute_source as source
from alpha.minute_factors import ENDS, N
from alpha.minute_source import require

# Freeze the audit table and raw input identities together, independently for each run.
MANIFEST_SHA = {
    False: "318d00230c8716cc8cff044eab2f7b7e05fa3760ba848effb96288e7cb78650e",
    True: "b0366aac9b9db5b04da1674ae804f8d02bf3848572092841ea3d7f4ef830ea60",
}
KEYS = ["signal", "code"]
FIELDS = ["open", "close", "volume", "amount"]
FACTORS = {
    "i_pm_shift": (
        "午后成交方向增强",
        "午后24根减早盘24根的方向占比，各为（涨额−跌额）/该段总额。任一段无成交则缺失。",
        1,
    ),
    "i_trim_flow": (
        "剔除最大额后的成交方向",
        "去掉全天成交额最大的一根（并列取最早），余下（涨额−跌额）/余下总额。余额为零则缺失。",
        1,
    ),
    "i_reversal": (
        "最大额后价格反转",
        (
            "全天成交额最大的一根（并列取最早）的涨跌符号取负，乘以下一根相对该根收盘的涨跌率。"
            "最大额根平盘、结束于11:30或15:00、下一根无成交时缺失。低值表示延续。"
        ),
        -1,
    ),
    "i_up_breadth": (
        "上涨时段广度",
        "仅计有成交的五分钟，（上涨根数−下跌根数）/有成交根数，平盘计入分母。无成交则缺失。",
        1,
    ),
    "i_vwap_shift": (
        "午后成交均价变化",
        "午后24根成交均价/早盘24根成交均价−1，各为该段总额/总股数。任一段无成交则缺失。",
        1,
    ),
}


def _verified(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"分钟文件摘要不符 {path}")
    return raw


def _archive(shadow):
    day = source.SHADOW_DAY
    directory = source.BASE / (
        "shadow/" + day + "/library" if shadow else "library/" + source.START
    )
    manifest = json.loads(_verified(directory / "manifest.json", MANIFEST_SHA[shadow]))
    data = _verified(directory / "table.parquet", manifest["summary"]["sha256"])
    audit = pq.read_table(
        pa.BufferReader(data),
        columns=KEYS + ["sample", "rows", "reason", "strict", "m_flow"],
    ).to_pandas()
    return audit, {item["file"]: item["sha256"] for item in manifest["inputs"]}


def _panel(raw, code, days):
    """Select exact calendar days before reading numeric values into the factor panel."""
    bars = pq.read_table(
        pa.BufferReader(raw), columns=["date", "time", "code", "adjustflag", *FIELDS]
    )
    bars = bars.filter(pc.is_in(bars["date"], value_set=pa.array(days)))
    expected = [d.replace("-", "") + end for d in days for end in ENDS]
    require(
        bars["date"].to_pylist() == [d for d in days for _ in ENDS]
        and bars["time"].to_pylist() == expected
        and bars["code"].to_pylist() == [code] * len(expected)
        and bars["adjustflag"].to_pylist() == ["3"] * len(expected),
        f"已核验分时原件日期、时刻、股票或复权口径错位 {code}",
    )
    return np.stack(
        [bars[k].cast(pa.float64()).to_numpy().reshape(len(days), N) for k in FIELDS]
    )


def _calculate(panel, prior):
    """Per-stock-day calculations for audited bars. An inconsistent input aborts the build."""
    require(panel.shape == (len(FIELDS), len(prior), N), "分时面板错位")
    opening, close, volume, amount = panel
    active = amount > 0
    require(
        np.isfinite(panel).all()
        and (opening > 0).all()
        and (close > 0).all()
        and (volume >= 0).all()
        and (amount >= 0).all()
        and np.array_equal(active, volume > 0)
        and (active.sum(axis=1) >= 24).all()
        and (active[:, :6].sum(axis=1) >= 3).all()
        and (active[:, -6:].sum(axis=1) >= 3).all(),
        "已核验分时价量异常",
    )
    prev = np.column_stack((opening[:, 0], close[:, :-1]))
    sign = np.sign(close - prev)
    signed = sign * amount
    # The prior trade-count rules guarantee positive denominators in each half
    # and after dropping exactly one bar. Keep original directions after dropping it.
    cash = amount.reshape(-1, 2, N // 2).sum(axis=2)
    flow = signed.reshape(-1, 2, N // 2).sum(axis=2) / cash
    vwap = cash / volume.reshape(-1, 2, N // 2).sum(axis=2)
    require(
        np.allclose(signed.sum(axis=1) / amount.sum(axis=1), prior, atol=1e-12, rtol=0),
        "复算分时成交方向与上期不符",
    )

    peak = amount.argmax(axis=1)
    keep = np.arange(N) != peak[:, None]
    trimmed = signed.sum(axis=1, where=keep) / amount.sum(axis=1, where=keep)
    # No bridging lunch, an inactive next bar, or the overnight gap.
    reversal = np.full(len(prior), np.nan)
    i = np.flatnonzero((peak + 1) % (N // 2) != 0)
    j = peak[i]
    eligible = (sign[i, j] != 0) & active[i, j + 1]
    i, j = i[eligible], j[eligible]
    # The accepted raw price grid is cents. Subtract on that grid before
    # division so equal relative moves have exactly equal ranks.
    cents = np.rint(close * 100)
    require(
        (np.abs(close * 100 - cents) <= 1e-6).all() and (cents > 0).all(),
        "分时收盘价不在分格点上",
    )
    reversal[i] = -sign[i, j] * (cents[i, j + 1] - cents[i, j]) / cents[i, j]
    breadth = sign.sum(axis=1, where=active) / active.sum(axis=1)
    values = np.column_stack(
        (
            flow[:, 1] - flow[:, 0],
            trimmed,
            reversal,
            breadth,
            vwap[:, 1] / vwap[:, 0] - 1,
        )
    )
    require(
        np.isfinite(values[:, [0, 1, 3, 4]]).all() and not np.isinf(reversal).any(),
        "日内因子非有限值",
    )
    return values


def build(rows, *, shadow=False):
    """Preserve caller order, including rejected rows and subsets, without reading labels."""
    audit, sources = _archive(shadow)
    requested = pd.MultiIndex.from_frame(rows[KEYS])
    require(requested.is_unique, "日内信号重复")
    matched = audit.set_index(KEYS, verify_integrity=True).reindex(requested)
    prior = rows["m_flow"].to_numpy(dtype=float, na_value=np.nan)
    require(
        matched.reason.notna().all()
        and np.array_equal(matched.strict.to_numpy(), rows["_strict"].to_numpy())
        and np.array_equal(matched.m_flow.to_numpy(), prior, equal_nan=True),
        "上期分钟审核表与输入错位",
    )
    valid = matched.reason.eq("ok").to_numpy()
    require(
        matched.rows[valid].eq(N).all() and np.array_equal(valid, np.isfinite(prior)),
        "分钟审核状态异常",
    )
    # Resolve the original filename from the complete audit universe, even when
    # only a prefix of the history is requested. Never use another day's bars.
    remaining = {requested[i]: i for i in np.flatnonzero(valid)}
    result = np.full((len(rows), len(FACTORS)), np.nan)
    first = source.SHADOW_DAY if shadow else source.START
    for code, left, right, signals in source.batch_keys(audit, first):
        days = [d for d in signals if (d, code) in remaining]
        if not days:
            continue
        indices = [remaining.pop((d, code)) for d in days]
        path = source.source_path(code, left, right)
        raw = _verified(path, sources[path.relative_to(source.BASE).as_posix()])
        result[indices] = _calculate(_panel(raw, code, days), prior[indices])
    require(not remaining, "缺少已核验的分钟原件")
    return pd.DataFrame(result, columns=list(FACTORS))
