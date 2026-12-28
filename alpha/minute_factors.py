"""Ten fixed 5-minute descriptors. No labels, model selection or execution logic."""

import numpy as np
import pandas as pd

from alpha.minute_source import require

# The times denote the END of a five-minute period. The lunch break contains no bars.
ENDS = tuple(
    f"{minute // 60:02d}{minute % 60:02d}00000"
    for opening in (9 * 60 + 30, 13 * 60)
    for minute in range(opening + 5, opening + 121, 5)
)
COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
N = 48
TOLERANCE = 0.005

FACTORS = {
    "m_open_ret": {
        "name": "开盘半小时涨跌",
        "formula": "10:00 收盘价 / 09:35 首根开盘价 − 1，不含隔夜跳空",
        "direction": 1,
    },
    "m_close_ret": {
        "name": "尾盘半小时反转",
        "formula": "15:00 收盘价 / 14:30 收盘价 − 1，预设低值优先",
        "direction": -1,
    },
    "m_vwap_gap": {
        "name": "收盘相对分时均价",
        "formula": "收盘价 /（全天 48 根成交额之和 / 成交股数之和）− 1",
        "direction": 1,
    },
    "m_flow": {
        "name": "分时成交方向",
        "formula": "Σ[五分钟涨跌方向 × 该段成交额] / 全日分时成交额，平盘为零",
        "direction": 1,
    },
    "m_tail_flow": {
        "name": "尾盘成交方向",
        "formula": "最后 6 根上涨成交额减下跌成交额，再除以该 6 根总成交额",
        "direction": 1,
    },
    "m_absorb": {
        "name": "早盘承压后收复",
        "formula": "首 6 根下跌减上涨的成交额占比取非负部分，乘以收盘在首 6 根开收价范围的位置，位置截断至 0 至 1",
        "direction": 1,
    },
    "m_consistency": {
        "name": "半小时方向一致性",
        "formula": "每 6 根计算上涨减下跌成交额的符号，8 个半小时分段取均值",
        "direction": 1,
    },
    "m_vol_corr": {
        "name": "分时价额相关",
        "formula": "48 根五分钟收益与 ln(1 + 成交额) 的相关系数，任一常数列则缺失",
        "direction": -1,
    },
    "m_concentration": {
        "name": "分时成交集中度",
        "formula": "48 根五分钟成交额占全天分时成交额比重的平方和",
        "direction": -1,
    },
    "m_downside": {
        "name": "分时下行波动占比",
        "formula": "负五分钟收益平方和 / 全部五分钟收益平方和，无波动则缺失",
        "direction": -1,
    },
}
DEFINITIONS = {
    "clock": "不复权 5 分钟数据，周信号日收盘后才可得。按北京时间以 09:35 至 11:30、13:05 至 15:00 为结束时刻。",
    "direction": "首根涨跌相对首根开盘，其余相对上一根收盘。正向取高，负向取低。全部为无量纲原始数值。",
    "scope": "成交额方向仅按价格分配，无法证明资金净流入、筹码归属或特定买方行为。仅限当日分时，未使用逐笔委托或盘口。",
    "quality": "每股每日 48 根，日期、时刻、交易状态、金额和价格对照不合格时全部因子留空。收盘须与日线一致，分时高低不得超过日线（合并开盘价后，任一边界内缩不超过收盘的 1% 或 1 分钱），另列开高低收完全匹配子样本。分时股数和金额各允许日线的 0.5% 或 50 个单位以内的绝对差。",
    "units": "原件价和额为元，量为股。日线价格按分读取，分钟价格先核对到分。",
    "trading": "全天至少 24 根有成交，首尾各 6 根中各至少 3 根有成交。单根成交额与股数乘价格区间的偏差须在 100 股按该根最高价折算额和该根成交额 1% 两者较大值另加 1 元以内。全天分时均价至多超出日线范围 1 分钱。",
}


def safe_ratio(x, y):
    x, y = np.broadcast_arrays(x, y)
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y != 0)


def formula(panel):
    """Vectorized over distinct stock-days. No dates outside each 48-row slice are used."""
    require(
        panel.ndim == 3 and panel.shape[1:] == (N, len(COLUMNS)), "不完整的分时面板"
    )
    o, _, _, c, v, a = panel.transpose(2, 0, 1)
    prev = np.concatenate([o[:, :1], c[:, :-1]], axis=1)
    ret = c / prev - 1
    cash = a.sum(axis=1)
    signed = np.sign(c - prev) * a
    opening = -safe_ratio(signed[:, :6].sum(axis=1), a[:, :6].sum(axis=1))
    opening_prices = np.concatenate((o[:, :6], c[:, :6]), axis=1)
    lo = opening_prices.min(axis=1)
    span = opening_prices.max(axis=1) - lo
    recovery = safe_ratio(c[:, -1] - lo, span)
    absorb = np.where(opening <= 0, 0.0, opening * recovery.clip(0, 1))
    x = ret - ret.mean(axis=1, keepdims=True)
    log_amount = np.log1p(a)
    y = log_amount - log_amount.mean(axis=1, keepdims=True)
    corr = safe_ratio(
        (x * y).sum(axis=1), np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    )
    corr[(np.ptp(ret, axis=1) == 0) | (np.ptp(log_amount, axis=1) == 0)] = np.nan
    answer = {
        "m_open_ret": c[:, 5] / o[:, 0] - 1,
        "m_close_ret": c[:, -1] / c[:, -7] - 1,
        "m_vwap_gap": c[:, -1] * v.sum(axis=1) / cash - 1,
        "m_flow": signed.sum(axis=1) / cash,
        "m_tail_flow": safe_ratio(signed[:, -6:].sum(axis=1), a[:, -6:].sum(axis=1)),
        "m_absorb": absorb,
        "m_consistency": np.sign(signed.reshape(-1, 8, 6).sum(axis=2)).mean(axis=1),
        "m_vol_corr": corr,
        "m_concentration": ((a / cash[:, None]) ** 2).sum(axis=1),
        "m_downside": safe_ratio(
            (np.minimum(ret, 0) ** 2).sum(axis=1), (ret * ret).sum(axis=1)
        ),
    }
    require(
        list(answer) == list(FACTORS)
        and not any(np.isinf(v).any() for v in answer.values()),
        "分时指标异常",
    )
    return answer


def validate(panel, daily, valid_clock):
    """Return one deterministic first rejection reason plus independent diagnostics per stock-day."""
    n = len(daily)
    require(
        panel.shape == (n, N, len(COLUMNS)) and len(valid_clock) == n,
        "日线和分钟数据错位",
    )
    o, h, l, c, v, a = panel.transpose(2, 0, 1)
    prices = panel[:, :, :4] * 100
    op, hi, lo, cl, vol, amt = daily.T
    # The opening auction may differ from the first five-minute opening. Explicitly
    # include the daily opening for the high-low check, but never change the actual bars.
    score = np.full(n, "ok", dtype=object)

    def reject(mask, reason):
        score[(score == "ok") & mask] = reason

    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        reject(~np.asarray(valid_clock, dtype=bool), "clock")
        reject(~np.isfinite(panel).all(axis=(1, 2)), "nonfinite")
        reject(
            (
                (prices <= 0)
                | (prices > 1e7)
                | (np.abs(prices - np.rint(prices)) > 1e-6)
            ).any(axis=(1, 2)),
            "price",
        )
        reject(((h < np.maximum(o, c)) | (l > np.minimum(o, c))).any(axis=1), "range")
        reject(
            ((v < 0) | (v != np.rint(v)) | (a < 0) | ((v == 0) != (a == 0))).any(
                axis=1
            ),
            "volume_amount",
        )
        traded = v > 0
        reject(
            (traded.sum(axis=1) < 24)
            | (traded[:, :6].sum(axis=1) < 3)
            | (traded[:, -6:].sum(axis=1) < 3),
            "too_few_trades",
        )
        # Actual five-minute data can miss transient extremes. Neither the
        # all-day range nor bar high/low is used as a model input. Report the
        # exact OHLC subset separately and record every discrepancy in fen.
        high_gap = hi - np.maximum(op, np.rint(h.max(axis=1) * 100))
        low_gap = np.minimum(op, np.rint(l.min(axis=1) * 100)) - lo
        edge_room = np.maximum(1, 0.01 * cl)
        reject(np.rint(c[:, -1] * 100) != cl, "daily_close")
        reject(
            (high_gap < 0)
            | (low_gap < 0)
            | (high_gap > edge_room)
            | (low_gap > edge_room),
            "daily_range",
        )
        volume_gap = v.sum(axis=1) - vol
        amount_gap = a.sum(axis=1) - amt
        reject(np.abs(volume_gap) > np.maximum(50, TOLERANCE * vol), "daily_volume")
        reject(np.abs(amount_gap) > np.maximum(50, TOLERANCE * amt), "daily_amount")
        vwap = safe_ratio(a.sum(axis=1), v.sum(axis=1))
        reject((vwap < (lo - 1) / 100) | (vwap > (hi + 1) / 100), "daily_vwap")
        # Rounded lots and rounded yuan can explain small deviations. A scale
        # error (lots vs shares, ten-thousands vs yuan) must not pass.
        room = np.maximum(100 * h, 0.01 * a) + 1
        reject(((a < l * v - room) | (a > h * v + room)).any(axis=1), "bar_notional")
        audit = {
            "volume_delta": volume_gap,
            "amount_delta": amount_gap,
            "volume_fraction": volume_gap / vol,
            "amount_fraction": amount_gap / amt,
            "auction_delta_fen": np.rint(o[:, 0] * 100) - op,
            "high_gap_fen": high_gap,
            "low_gap_fen": low_gap,
        }
    for values in audit.values():
        values[~np.isfinite(values)] = np.nan
    return score, audit


def extract(frame, code, days, daily):
    """Keep the full input universe, marking unusable rows rather than backfilling."""
    require(len(days) > 0 and days == sorted(set(days)), "周信号重复或乱序")
    require(
        frame[["code", "date", "adjustflag"]].notna().all(axis=None)
        and frame.code.eq(code).all()
        and frame.adjustflag.eq("3").all(),
        "非指定股票或复权口径错误",
    )
    require(frame.date.is_monotonic_increasing, "分钟日期逆序")
    chosen = frame[frame.date.isin(days)]
    counts = chosen.date.value_counts().reindex(days, fill_value=0).to_numpy()
    valid_ids = np.flatnonzero(counts == N)
    accepted_days = np.asarray(days)[valid_ids]
    scores = pd.DataFrame(np.nan, index=np.arange(len(days)), columns=list(FACTORS))
    audit = pd.DataFrame(
        {
            "signal": days,
            "code": code,
            "rows": counts,
            "reason": np.where(counts == 0, "missing", "count"),
        }
    )
    for k in (
        "volume_delta",
        "amount_delta",
        "volume_fraction",
        "amount_fraction",
        "auction_delta_fen",
        "high_gap_fen",
        "low_gap_fen",
    ):
        audit[k] = np.nan
    if valid_ids.size:
        x = chosen[chosen.date.isin(accepted_days)]
        try:
            values = x[COLUMNS].to_numpy(dtype=float, na_value=np.nan)
        except (ValueError, TypeError):
            values = (
                x[COLUMNS]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=float, na_value=np.nan)
            )
        panel = values.reshape(-1, N, len(COLUMNS))
        times = x.time.fillna("").to_numpy().reshape(-1, N)
        expected = [[day.replace("-", "") + t for t in ENDS] for day in accepted_days]
        valid_clock = (times == np.asarray(expected, dtype=object)).all(axis=1)
        daily_values = np.asarray([daily[day] for day in accepted_days], dtype=float)
        reason, stats = validate(panel, daily_values, valid_clock)
        audit.loc[valid_ids, "reason"] = reason
        for k, values in stats.items():
            audit.loc[valid_ids, k] = values
        ok = reason == "ok"
        if np.any(ok):
            scores.loc[valid_ids[ok], list(FACTORS)] = pd.DataFrame(
                formula(panel[ok])
            ).to_numpy()
    audit["strict"] = audit.reason.eq("ok") & audit[
        ["auction_delta_fen", "high_gap_fen", "low_gap_fen"]
    ].eq(0).all(axis=1)
    return pd.concat([audit, scores], axis=1)
