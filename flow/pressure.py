"""Daily bars encode price pressure, never aggressor IDs or signed cash flows."""

import numpy as np
import pandas as pd

from features import div
from reconcile import checked

PRESSURE = [
    "close5",
    "close20",
    "up5",
    "up20",
    "segments",
    "agreement",
    "volume_ratio",
    "turn_20",
    "turn_ratio",
]
DIRECTIONS = {1: "持续偏强", 0: "未形成一致方向", -1: "持续偏弱", 2: "资料不足"}


def classify(blocks, positive, negative, valid):
    n = (blocks > 0).sum(axis=1)
    m = (blocks < 0).sum(axis=1)
    plus = (n >= 3) & (blocks[:, -1] > 0) & positive
    minus = (m >= 3) & (blocks[:, -1] < 0) & negative
    checked(not np.any(plus & minus), "directions overlap")
    return np.select([~valid, plus, minus], [2, 1, -1], default=0).astype(np.int8)


def daily(high, low, close, reference, amount, active):
    """Each row is one ticker-signal pair, in ascending session order."""
    arrays = [
        np.asarray(v, dtype=np.float64) for v in (high, low, close, reference, amount)
    ]
    h, l, c, p, a = arrays
    checked(np.isin(active, [0, 1]).all(), "missing or invalid trading status")
    active = np.asarray(active, dtype=bool)
    checked(
        active.ndim == 2
        and active.shape[1] == 20
        and all(v.shape == active.shape for v in arrays),
        "need aligned 20-session windows",
    )
    valid = active & np.isfinite(h + l + c + p + a) & (l > 0) & (p > 0) & (a > 0)
    checked(
        np.all(~valid | ((l <= c) & (c <= h))), "invalid high or low in pressure panel"
    )
    position = np.divide(
        2 * c - h - l, h - l, where=valid & (h > l), out=np.zeros_like(c)
    )
    direction = np.where(valid, np.sign(c - p), 0.0)
    amounts = np.where(valid, a, 0.0)
    count = valid.reshape(-1, 4, 5).sum(axis=2)
    usable = (count >= 4).all(axis=1)

    def sums(values):
        return values.reshape(-1, 4, 5).sum(axis=2)

    total = sums(amounts)
    dollars = total.sum(axis=1)
    hi = sums(amounts * position)
    up = sums(amounts * direction)
    high_part, up_part = div(hi, total), div(up, total)
    high_total = div(hi.sum(axis=1), dollars)
    up_total = div(up.sum(axis=1), dollars)
    # Treat rounded-off zero as neutral, including coincident highs and lows.
    pulses = np.where(
        (high_part > 1e-12) & (up_part > 1e-12),
        1,
        np.where((high_part < -1e-12) & (up_part < -1e-12), -1, 0),
    )
    label = classify(
        pulses,
        (high_total > 1e-12) & (up_total > 1e-12),
        (high_total < -1e-12) & (up_total < -1e-12),
        usable,
    )
    votes = np.where(
        (position > 0) & (direction > 0),
        1,
        np.where((position < 0) & (direction < 0), -1, 0),
    )
    ratio = div(
        div(total[:, -1], count[:, -1]),
        div(total[:, :3].sum(axis=1), count[:, :3].sum(axis=1)),
    )
    frame = pd.DataFrame(
        {
            "close5": high_part[:, -1],
            "close20": high_total,
            "up5": up_part[:, -1],
            "up20": up_total,
            "segments": pulses.sum(axis=1) / 4,
            "agreement": div(votes.sum(axis=1), count.sum(axis=1)),
            "volume_ratio": ratio,
            "buy_days": (votes == 1).sum(axis=1),
            "sell_days": (votes == -1).sum(axis=1),
            "valid_days": count.sum(axis=1),
            "amount20": dollars,
            "label": label,
        }
    )
    for k in range(4):
        frame[f"p{k + 1}"] = np.where(count[:, k] >= 4, pulses[:, k], np.nan)
        frame[f"clv{k + 1}"] = np.where(count[:, k] >= 4, high_part[:, k], np.nan)
        frame[f"dir{k + 1}"] = np.where(count[:, k] >= 4, up_part[:, k], np.nan)
    frame.loc[~usable, PRESSURE[:7]] = np.nan
    return frame


def from_panel(panel, rows):
    t, j = rows.t.to_numpy(), rows.j.to_numpy()
    checked(
        len(t) > 0
        and np.issubdtype(t.dtype, np.integer)
        and np.issubdtype(j.dtype, np.integer)
        and t.min() >= 19
        and t.max() < len(panel.days)
        and j.min() >= 0
        and j.max() < panel.c.shape[1],
        "missing past bars or invalid panel coordinates",
    )
    frames = []
    for i in range(0, len(rows), 4096):
        index = (t[i : i + 4096, None] + np.arange(-19, 1), j[i : i + 4096, None])
        frames.append(
            daily(
                *(
                    a[index]
                    for a in [
                        panel.h,
                        panel.low,
                        panel.c,
                        panel.prev,
                        panel.amount,
                        panel.active,
                    ]
                )
            )
        )
    out = pd.concat(frames, ignore_index=True)
    out.index = rows.index
    return out
