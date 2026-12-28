"""Two independently versioned panels. No pooled stock IDs or cross-boundary targets."""

import numpy as np
import pandas as pd

from features import blocks, weekly_indices
from flow import PLAN
from flow.pressure import PRESSURE, from_panel
from flow.quotes import RECEIPT, VALUES
from growth import CACHE as OLD
from growth.design import load
from growth.model import extras, score_times, value_panels
from ingest import DATA, ROOT, sha
from reconcile import checked
from regime import RULES
from regime.state import observe
from rotation import PLAN as ROTATION
from rotation.factors import build as sector_scores
from rotation.factors import prices
from signals import load_features

VALUE = ["ep", "bp", "sp", "cfp", "quality_proxy", "margin_proxy"]
SECTOR = ["peer", "relative"]
MARKET = ["gap", "change", "breadth", "drop", "vol", "state_no"]
KINDS = {"pressure": PRESSURE, "value": VALUE, "sector": SECTOR, "market": MARKET}
STATES = {"rise": 1, "mixed": 0, "fall": -1, "stress": -2}
IDS = ["t", "j", "code", "signal", "execute", "industry"]


def extra_values(m, x, recent):
    fields = ["date", "code", "turn", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]
    raw = pd.read_parquet(OLD / "values.parquet", columns=fields)
    if recent:
        meta = load(RECEIPT)
        checked(
            sha(VALUES) == meta["values"]
            and all(sha(ROOT / p) == d for p, d in meta["inputs"].items()),
            "换手估值源变化",
        )
        raw = pd.concat(
            [
                raw.loc[raw.date.ge("2024-04-01") & raw.code.isin(m.panel.codes)],
                pd.read_parquet(VALUES),
            ],
            ignore_index=True,
        )
        checked(raw.date.max() == m.last, "最新估值过期")
    # growth.model.value_panels explicitly forbids dates after 2024, so build
    # the separate later arrays with equivalent keys and an independent boundary.
    lag = load(PLAN)["learner"]["valuation_lag"]
    if recent:
        p = m.panel
        t, j = raw.date.map(p.t), raw.code.map(p.j)
        checked(
            not raw.duplicated(["code", "date"]).any()
            and t.notna().all()
            and j.notna().all()
            and raw.date.max() <= m.last,
            "近期估值日期或代码异常",
        )
        panels = {}
        for col in fields[2:]:
            y = np.full(p.c.shape, np.nan)
            y[t.to_numpy(), j.to_numpy()] = raw[col].to_numpy()
            panels[col] = y
    else:
        panels = value_panels(m.panel, raw)
    q = extras(m.panel, x, panels, lag)
    s = panels["psTTM"][x.t.to_numpy() - lag, x.j.to_numpy()]
    q["margin_proxy"] = np.where(s > 0, s * q.ep.to_numpy(), np.nan)
    out = q[VALUE + ["turn_20", "turn_ratio"]].copy()
    out["value_date"] = np.asarray(m.days)[x.t.to_numpy() - lag]
    checked(np.isfinite(out.turn_20).all(), "换手缺失")
    return out


def recent_rows(m):
    p = m.panel
    final = len(m.days) - 1
    checked(
        m.days[-1] == load(PLAN)["dates"]["snapshot"]
        and final in weekly_indices(m.all_days),
        "尚未完成整周",
    )
    times, ids = [], []
    for t in weekly_indices(m.days) + [final]:
        if t < final and m.days[t + 1] < "2025-01-01":
            continue
        when = m.days[t if t == final else t + 1]
        # Final snapshot is a description of current constituents, with no
        # assumed order, next-day composition, return or execution date.
        j = p.eligible(t, m.universe.members(when, m.days[t]), m.cfg)
        checked(len(j) >= 200, "可观察股票不足")
        times.extend([t] * len(j))
        ids.extend(j)
    t, j = np.asarray(times, dtype=np.int32), np.asarray(ids, dtype=np.int32)
    return pd.concat(
        [blocks(p, t[i : i + 4096], j[i : i + 4096]) for i in range(0, len(t), 4096)],
        ignore_index=True,
    )


def observed_context(m, day, rows, spec, regime):
    """Use same-day membership for sector peers. Never include the issuer itself."""
    p = m.panel
    t = p.t[day]
    vintage = max(d for d in m.sectors if d < day)
    industries = m.sectors[vintage]
    state = observe(m, day, regime)
    sector, peers, market = sector_scores(m, day, spec)
    actual = p.eligible(t, m.universe.members(day, day), m.cfg)
    labels = np.asarray([industries[c] for c in p.codes[actual]])
    other_prices = prices(p, t, actual)[:, 0]
    group = {}
    for label in market:
        mask = labels == label
        group[label] = (actual[mask], other_prices[mask])
    cols = rows.j.to_numpy()
    ret = prices(p, t, cols)[:, 0]
    rank_by_sector = {a["name"]: a["rank"] for a in sector["rows"]}
    entries = []
    for j, move in zip(cols, ret, strict=True):
        code = p.codes[j]
        name = industries.get(code, "")
        match = group.get(name)
        if match is None:
            entries.append((np.nan, np.nan, 0, np.nan))
            continue
        ids, changes = match
        others = changes[ids != j]
        checked(len(others) >= spec["minimum"] - 1, "行业可比股票不足")
        score = peers.get(code, market[name])
        entries.append(
            (score, move - float(np.median(others)), len(others), rank_by_sector[name])
        )
    frame = pd.DataFrame(
        entries, columns=SECTOR + ["peer_n", "industry_rank"], index=rows.index
    )
    frame["ranked_industries"] = len(market)
    frame["industry_date"] = vintage
    frame["state"] = state["state"]
    frame["state_no"] = STATES[state["state"]]
    for k in MARKET[:-1]:
        frame[k] = state[k]
    return frame


def context(m, z):
    regime, spec = load(RULES), load(ROTATION)
    out = [
        observed_context(m, day, week, spec, regime)
        for day, week in z.groupby("signal", sort=False)
        if day > min(m.sectors) and day >= "2016-10-01"
    ]
    ans = pd.concat(out).reindex(z.index)
    checked(
        ans.loc[z.signal >= "2016-12-30", MARKET].notna().all().all(), "市场状态缺口"
    )
    return ans


def future(p, x):
    t, j = x.t.to_numpy(), x.j.to_numpy()
    end = t + 21
    loc = np.flatnonzero(end < len(p.days))
    ok = p.open_active[t[loc] + 1, j[loc]] & p.open_active[end[loc], j[loc]]
    idx = loc[ok]
    y = np.full(len(x), np.nan)
    y[idx] = p.adj_open[end[idx], j[idx]] / p.adj_open[t[idx] + 1, j[idx]] - 1
    checked((y[idx] > -1).all() and np.isfinite(y[idx]).all(), "20日标签无效")
    result = pd.DataFrame({"t": t, "j": j, "rank_end": end, "gain": y})
    result["rank_label"] = result.groupby("t", sort=False).gain.rank(pct=True) - 0.5
    return result


def panel(m, *, recent=False, folder=None):
    if recent:
        x = recent_rows(m)
        cols = load(DATA / "dev/features.json")["columns"]
    else:
        meta, x, _ = load_features(m)
        cols = meta["columns"]
    checked(
        x.index.equals(pd.RangeIndex(len(x)))
        and not x.duplicated(["t", "j"]).any()
        and x.t.is_monotonic_increasing
        and len(cols) == 158,
        "价格样本错位",
    )
    z = x[["t", "j"]].copy()
    z["code"] = m.panel.codes[z.j.to_numpy()]
    z["signal"] = np.asarray(m.days)[z.t.to_numpy()]
    z["execute"] = np.append(np.asarray(m.days), "")[z.t.to_numpy() + 1]
    maps = {d: m.industry(d) for d in z.signal.unique() if d > min(m.sectors)}
    z["industry"] = [
        maps.get(d, {}).get(c, "") for d, c in zip(z.signal, z.code, strict=True)
    ]
    z["sample"] = np.where(
        z.execute.eq(""),
        "snapshot",
        np.where(z.execute < "2017-01-01", "train", "recent" if recent else "dev"),
    )
    if not recent:
        checked(
            z.loc[z["sample"].eq("dev"), "t"].unique().tolist() == score_times(m),
            "开发周历缺漏",
        )
    checked(not (z.industry.eq("") & z["sample"].ne("train")).any(), "行业分类缺失")
    z = pd.concat(
        [z, from_panel(m.panel, z), extra_values(m, x, recent), context(m, z)], axis=1
    )
    checked(z.columns.is_unique and z.value_date.lt(z.signal).all(), "估值时点有误")
    blocks_x = {"technical": x[cols].copy()}
    for k, fields in KINDS.items():
        blocks_x[k] = (
            z[fields]
            if k == "market"
            else z.groupby("t", sort=False)[fields].rank(pct=True)
        ).astype("float32")
    # Keep raw linkages in the observation table. No future field enters X.
    z[["CORR20", "CORD30"]] = x[["CORR20", "CORD30"]]
    y = future(m.panel, x)
    if not recent:
        expected = pd.read_parquet(
            folder / "training_outcomes.parquet", columns=list(y)
        )
        pd.testing.assert_frame_equal(y, expected, check_exact=True, check_dtype=False)
    checked(
        np.array_equal(z[["t", "j"]].to_numpy(), y[["t", "j"]].to_numpy())
        and all(
            v.index.equals(z.index) and not np.isinf(v.values).any()
            for v in blocks_x.values()
        ),
        "模型输入与观察标签不齐",
    )
    return z, blocks_x, y
