"""Cross-section is built from adjusted close history as known on the signal day."""

import re

import numpy as np
import pandas as pd

from reconcile import checked


def prices(panel, t, cols):
    checked(t >= 60 and len(set(cols)) == len(cols), "insufficient history or duplicate")
    x = panel.c[t - 60 : t + 1, cols] * panel.factor[t - 60 : t + 1, cols]
    checked(np.isfinite(x).all() and (x > 0).all(), "missing constituent close")
    return np.column_stack(
        [x[-1] / x[-21] - 1, x[-21] / x[0] - 1, x[-1] > x[-60:].mean(axis=0) * (1 + 1e-12)]
    )


def aggregate(values):
    out = np.median(values, axis=-2)
    out[..., 2] = values[..., 2].mean(axis=-1)
    return out.round(12)


def strength(values, opponents, weights):
    diff = values[..., None, :] - opponents
    return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=-2) @ np.asarray(weights)


def rank(codes, industries, values, spec):
    codes = np.array(codes)
    labels = np.array(industries)
    checked(
        len(codes) == len(set(codes)) == len(labels)
        and values.shape == (len(codes), 3)
        and np.isfinite(values).all()
        and np.isin(values[:, 2], [0, 1]).all()
        and all(isinstance(k, str) and re.match(r"^[A-Z][0-9]{2}.+", k) for k in labels),
        "bad industry cross section",
    )
    parts = {name: np.flatnonzero(labels == name) for name in sorted(set(labels))}
    ids = [name for name, ids in parts.items() if len(ids) >= spec["minimum"]]
    checked(
        len(ids) >= 2 and spec["minimum"] >= 3 and sum(spec["weights"]) == 1,
        "too few comparable industries or invalid weights",
    )
    board = np.stack([aggregate(values[parts[k]]) for k in ids])
    rows, peer, market = [], {}, {}
    for i, k in enumerate(ids):
        own = parts[k]
        group = values[own]
        other = np.delete(board, i, axis=0)
        factor = float(strength(board[i], other, spec["weights"]))
        market[str(k)] = factor
        rows.append(
            {
                "name": str(k),
                "n": len(own),
                "recent": float(board[i, 0]),
                "earlier": float(board[i, 1]),
                "breadth": float(board[i, 2]),
                "above": int(group[:, 2].sum()),
                "score": factor,
            }
        )
        # For each stock, form the same sector statistic from all *other* names.
        count = len(group)
        matrix = np.broadcast_to(group, (count, count, 3))
        others = matrix[~np.eye(count, dtype=bool)].reshape(count, count - 1, 3)
        scores = strength(aggregate(others), other, spec["weights"])
        peer.update(zip(codes[own], scores.tolist(), strict=True))
    # Stable code ordering breaks displayed ties only. No extra bonus for position.
    rows.sort(key=lambda a: (-round(a["score"], 12), a["name"]))
    start = 1
    for i, row in enumerate(rows):
        if i and round(row["score"], 12) != round(rows[i - 1]["score"], 12):
            start = i + 1
        row["rank"] = start
    return rows, peer, market


def build(m, day, spec):
    t = m.panel.t[day]
    names = m.universe.members(day, day)
    checked(len(names) == 300 and all(m.panel.close(t, c) > 0 for c in names), "missing member")
    cols = m.panel.eligible(t, names, m.cfg)
    vintage = max(d for d in m.sectors if d < day)
    codes = m.panel.codes[cols]
    inds = [m.sectors[vintage].get(c, "") for c in codes]
    rows, peers, market = rank(codes, inds, prices(m.panel, t, cols), spec)
    n = sum(r["n"] for r in rows)
    return (
        {
            "signal": day,
            "industry_date": vintage,
            "eligible": len(codes),
            "covered": n,
            "industry_count": len(set(inds)),
            "rows": rows,
        },
        peers,
        market,
    )


def blend(stock, peer, weight):
    raw = np.asarray(stock, dtype=float)
    adj = np.asarray(peer, dtype=float)
    checked(
        0 <= weight <= 1
        and len(raw) > 1
        and raw.shape == adj.shape
        and np.isfinite(raw).all()
        and np.isfinite(adj).all()
        and (adj >= 0).all()
        and (adj <= 1).all(),
        "invalid stock inputs",
    )
    q = (pd.Series(raw).rank(method="average").to_numpy() - 1) / (len(raw) - 1)
    return (1 - weight) * q + weight * adj


def weeks(m, z, spec):
    data = z.copy()
    history = []
    previous = {}
    checked(z.index.is_unique and z.signal.is_monotonic_increasing, "invalid source records")
    for day, frame in z.groupby("signal", sort=False):
        info, peers, sector = build(m, day, spec)
        codes = frame.code.tolist()
        labels = frame.industry.tolist()
        checked(
            frame.execute.nunique() == 1
            and m.days[m.panel.t[day] + 1] == frame.execute.iloc[0]
            and all(
                m.sectors[info["industry_date"]].get(c) == k
                for c, k in zip(codes, labels, strict=True)
            ),
            "shifted sector or order date",
        )
        # New constituents already announced for the next session may not be in today's panel.
        factor = [peers.get(c, sector.get(k, 0.5)) for c, k in zip(codes, labels, strict=True)]
        for f in ("leader", "price"):
            data.loc[frame.index, f] = blend(frame[f].values, factor, spec["blend"])
        for item in info["rows"]:
            item["previous"] = previous.get(item["name"])
        previous = {r["name"]: r["rank"] for r in info["rows"]}
        history.append({**info, "execute": frame.execute.iloc[0]})
    checked(
        len(history) == 408 and history[-1]["execute"] <= "2024-12-31", "development history only"
    )
    return history, data
