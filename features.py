"""Causal weekly feature matrix. Vectorized implementation of the Qlib Alpha158 formulas.

Reference: https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py
Only complete windows are accepted. The label is in an entirely separate table.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from assemble import quarter_dates
from ingest import DATA, RAW, ROOT, THROUGH, sha, write_json
from ledger import Action, Bar
from reconcile import checked
from universe import Universe, blocked, calendar

CONFIG = ROOT / "experiment.json"
WINDOWS = (5, 10, 20, 30, 60)


def div(x, y):
    return np.divide(
        x,
        y,
        out=np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan),
        where=np.abs(y) > 1e-12,
    )


def corr(x, y):
    a, b = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    return div((a * b).sum(axis=1), np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)))


def alpha158(o, h, low, c, v, vwap):
    """Inputs are parallel (samples × time) arrays, newest *known* quotation at the right."""
    if c.ndim != 2 or c.shape[1] < 61 or not all(a.shape == c.shape for a in (o, h, low, v, vwap)):
        raise ValueError("require aligned 61+ session windows")
    op, H, L, C, V = (a[:, -1] for a in [o, h, low, c, v])
    upper = H - np.maximum(op, C)
    lower = np.minimum(op, C) - L
    span = H - L + 1e-12
    skew = 2 * C - H - L
    data = dict(
        KMID=(C - op) / op,
        KLEN=(H - L) / op,
        KMID2=(C - op) / span,
        KUP=upper / op,
        KUP2=upper / span,
        KLOW=lower / op,
        KLOW2=lower / span,
        KSFT=skew / op,
        KSFT2=skew / span,
        OPEN0=op / C,
        HIGH0=H / C,
        LOW0=L / C,
        VWAP0=vwap[:, -1] / C,
    )
    for n in WINDOWS:
        x, y = c[:, -n:], v[:, -n:]
        hh, ll = h[:, -n:], low[:, -n:]
        diff = x - c[:, -n - 1 : -1]
        vdiff = y - v[:, -n - 1 : -1]
        ret = x / c[:, -n - 1 : -1]
        w = np.abs(ret - 1) * y
        clock = np.arange(n) - (n - 1) / 2
        avg = x.mean(axis=1)
        slope = (x * clock).sum(axis=1) / (clock @ clock)
        fit = avg + slope * clock[-1]
        r2 = div(slope**2 * (clock @ clock), np.sum((x - avg[:, None]) ** 2, axis=1))
        hi = hh.max(axis=1)
        lo = ll.min(axis=1)
        high_pos = (hh.argmax(axis=1) + 1) / n
        low_pos = (ll.argmin(axis=1) + 1) / n
        up = (diff > 0).mean(axis=1)
        down = (diff < 0).mean(axis=1)
        dollar = np.abs(diff).sum(axis=1) + 1e-12
        units = np.abs(vdiff).sum(axis=1) + 1e-12
        pct = ((x < C[:, None]).sum(axis=1) + ((x == C[:, None]).sum(axis=1) + 1) / 2) / n
        with np.errstate(invalid="ignore", divide="ignore"):
            log_change = np.log1p(div(y, v[:, -n - 1 : -1]))
        part = dict(
            ROC=c[:, -n - 1] / C,
            MA=avg / C,
            STD=x.std(axis=1, ddof=1) / C,
            BETA=slope / C,
            RSQR=r2,
            RESI=(C - fit) / C,
            MAX=hi / C,
            MIN=lo / C,
            QTLU=np.quantile(x, 0.8, axis=1) / C,
            QTLD=np.quantile(x, 0.2, axis=1) / C,
            RANK=pct,
            RSV=(C - lo) / (hi - lo + 1e-12),
            IMAX=high_pos,
            IMIN=low_pos,
            IMXD=high_pos - low_pos,
            CORR=corr(x, np.log1p(y)),
            CORD=corr(ret, log_change),
            CNTP=up,
            CNTN=down,
            CNTD=up - down,
            SUMP=np.maximum(diff, 0).sum(axis=1) / dollar,
            SUMN=np.maximum(-diff, 0).sum(axis=1) / dollar,
            SUMD=diff.sum(axis=1) / dollar,
            VMA=y.mean(axis=1) / (V + 1e-12),
            VSTD=y.std(axis=1, ddof=1) / (V + 1e-12),
            WVMA=w.std(axis=1, ddof=1) / (w.mean(axis=1) + 1e-12),
            VSUMP=np.maximum(vdiff, 0).sum(axis=1) / units,
            VSUMN=np.maximum(-vdiff, 0).sum(axis=1) / units,
            VSUMD=vdiff.sum(axis=1) / units,
        )
        data.update({key + str(n): value for key, value in part.items()})
    checked(len(data) == 158, "feature count")
    return pd.DataFrame(data, dtype="float32").replace([np.inf, -np.inf], np.nan)


def causal_adjustments(close, preclose):
    # f[t] is determined by observations up to t; subsequent dividends never revise old values.
    factor = np.ones(close.shape, dtype=np.float64)
    valid = (close[:-1] > 0) & (preclose[1:] > 0)
    np.divide(close[:-1], preclose[1:], out=factor[1:], where=valid)
    return factor.cumprod(axis=0)


def weekly_indices(days):
    weeks = [date.fromisoformat(d).isocalendar()[:2] for d in days]
    return [i for i in range(len(days) - 1) if weeks[i] != weeks[i + 1]]


def forward_label(adj_open, active, t, j):
    # The endpoint must already be observable when the training set is formed.
    valid = active[t + 1, j] & active[t + 6, j]
    return np.where(valid, div(adj_open[t + 6, j], adj_open[t + 1, j]) - 1, np.nan)


class Panel:
    def __init__(self, frame, days):
        self.days = days
        self.t = {d: i for i, d in enumerate(days)}
        self.codes = np.array(sorted(frame.code.unique()))
        self.j = {c: i for i, c in enumerate(self.codes)}
        rows = frame.date.map(self.t).to_numpy()
        cols = frame.code.map(self.j).to_numpy()

        def array(field, dtype=np.float64):
            x = np.zeros((len(days), len(self.codes)), dtype=dtype)
            x[rows, cols] = frame[field].to_numpy()
            return x

        self.o, self.h, self.low, self.c, self.prev = [
            array(k, np.int32) for k in ("open", "high", "low", "close", "preclose")
        ]
        self.active = array("tradestatus", bool)
        self.open_active = array("open_active", bool) if "open_active" in frame else self.active
        self.st = array("isST", bool)
        self.amount = array("amount")
        self.volume = array("volume")
        self.factor = causal_adjustments(self.c, self.prev)
        self.adj_open = self.o * self.factor / 100
        self.adv = pd.DataFrame(self.amount).rolling(20).mean().to_numpy()

    def bars(self, t, c):
        j = self.j[c]
        if not self.c[t, j]:
            return None
        return Bar(
            int(self.o[t, j]), int(self.prev[t, j]), bool(self.open_active[t, j]), bool(self.st[t, j])
        )

    def close(self, t, c):
        return int(self.c[t, self.j[c]])

    def windows(self, t, j):
        rows = t[:, None] + np.arange(-120, 1)
        idx = (rows, j[:, None])
        factor = self.factor[idx]
        o, h, low, c = (x[idx] * factor / 100 for x in [self.o, self.h, self.low, self.c])
        v = self.volume[idx] / factor
        avg = div(self.amount[idx], v)
        return o, h, low, c, v, avg

    def eligible(self, t, universe, cfg):
        j = np.array([self.j[c] for c in universe], dtype=int)
        if t < cfg["min_history"]:
            return j[:0]
        valid = (
            self.active[t, j]
            & ~self.st[t, j]
            & (self.adv[t, j] >= cfg["min_daily_amount_20"])
            & (self.active[t - 59 : t + 1, j].sum(axis=0) >= cfg["min_active_60"])
            & (self.c[t - cfg["min_history"] : t + 1, j] > 0).all(axis=0)
        )
        return j[valid]


class Market:
    def __init__(self, tag="dev"):
        self.path = DATA / tag
        self.cfg = json.loads(CONFIG.read_bytes())
        self.manifest = json.loads((self.path / "manifest.json").read_bytes())
        checked(
            not self.manifest["summary"]["issues"] and not self.manifest["summary"]["partial"],
            "dataset did not pass checks",
        )
        for key, digest in {**self.manifest["inputs"], **self.manifest["outputs"]}.items():
            checked(sha(ROOT / key) == digest, f"snapshot changed: {key}")
        self.last = THROUGH if tag == "all" else "2024-12-31"
        self.all_days = calendar()
        self.days = [d for d in self.all_days if d <= self.last]
        self.panel = Panel(pd.read_parquet(self.path / "bars.parquet"), self.days)
        self.universe = Universe()
        self.index = pd.read_parquet(
            DATA / ("benchmarks_all.parquet" if tag == "all" else "benchmarks.parquet")
        )
        self.trend = (self.index["000300"] >= self.index["000300"].rolling(120).mean()).to_dict()
        self.actions = defaultdict(list)
        for e in json.loads((self.path / "actions.json").read_bytes()):
            for k in ("cash", "gift", "split"):
                e[k] = Decimal(e[k])
            self.actions[e["ex"]].append(Action(**e))
        self.sectors = {}
        for d in quarter_dates(tag == "all"):
            df = pd.read_parquet(RAW / "sectors" / f"{d}.parquet")
            checked(df.updateDate.max() <= d and not df.code.duplicated().any(), "bad sector vintage")
            self.sectors[d] = dict(zip(df.code, df.industry, strict=True))
        self.key = hashlib.sha256(
            (self.manifest["snapshot"] + sha(CONFIG) + sha(Path(__file__))).encode()
        ).hexdigest()

    def industry(self, signal):
        asof = max(d for d in self.sectors if d < signal)
        return self.sectors[asof]


def blocks(panel, t, j):
    o, h, low, c, v, vwap = panel.windows(t, j)
    x = alpha158(o, h, low, c, v, vwap)
    x["momentum"] = c[:, -1] / c[:, -61] - 1
    x["medium"] = c[:, -21] / c[:, 0] - 1
    x["volatility"] = np.std(c[:, -60:] / c[:, -61:-1] - 1, axis=1, ddof=1)
    x.insert(0, "t", t)
    x.insert(1, "j", j)
    return x


def materialize(m):
    panel = m.panel
    calendar_days = m.all_days
    times = []
    ids = []
    skips = []
    for t in weekly_indices(calendar_days):
        signal, execute = calendar_days[t : t + 2]
        if signal < m.cfg["train_start"] or execute > m.last:
            continue
        if blocked(signal) or blocked(execute):
            skips.append(signal)
            continue
        names = m.universe.members(execute, signal)
        j = panel.eligible(t, names, m.cfg)
        checked(len(j) > m.cfg["positions"], f"insufficient eligible names at {signal}")
        times.extend([t] * len(j))
        ids.extend(j)
    times = np.asarray(times, dtype=np.int32)
    ids = np.asarray(ids, dtype=np.int32)
    x = pd.concat(
        [blocks(panel, times[i : i + 4096], ids[i : i + 4096]) for i in range(0, len(times), 4096)],
        ignore_index=True,
    )
    columns = x.columns.tolist()[2:-3]
    last = times + 6
    usable = last < len(m.days)
    labels = np.full(len(x), np.nan)
    labels[usable] = forward_label(panel.adj_open, panel.open_active, times[usable], ids[usable])
    y = pd.DataFrame(dict(t=times, j=ids, available=last, label=labels))
    y["target"] = y.groupby("t").label.rank(pct=True) - 0.5
    checked(len(columns) == 158 and x[columns].notna().mean().min() > 0.75, "bad feature coverage")
    x.to_parquet(m.path / "features.parquet", index=False, compression="zstd")
    y.to_parquet(m.path / "labels.parquet", index=False, compression="zstd")
    info = dict(
        key=m.key,
        rows=len(x),
        width=len(columns),
        weeks=x.t.nunique(),
        first=m.days[times[0]],
        last=m.days[times[-1]],
        skips=skips,
        columns=columns,
        unobservable=int(y.label.isna().sum()),
        features=sha(m.path / "features.parquet"),
        labels=sha(m.path / "labels.parquet"),
    )
    write_json(m.path / "features.json", info)
    print({k: v for k, v in info.items() if k not in ["columns", "features", "labels", "key"]})
    return x, y


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holdout", action="store_true")
    args = p.parse_args()
    materialize(Market("all" if args.holdout else "dev"))
