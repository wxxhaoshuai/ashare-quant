"""After the historical screen but before the first open, register all 41 single additions.

Only the previously sealed feature snapshot is scored. No cash, shares, orders,
live quotes or brokerage state. Future comparisons are gross, static and paired.
"""

from math import ceil

import numpy as np
import pandas as pd

from alpha import (
    OUT,
    PLAN,
    blend,
    contribution,
    design,
    live_panel,
    panel,
    safeguard,
    shadow,
    storage,
    training,
)
from alpha.common import guard, read, sha
from forward.clock_cn import now
from forward.strategy import choose

ROOT = OUT / "single_observation"
TABLE = ROOT / "members.parquet"
INFO = ROOT / "detail.json"
COMPLETE = ROOT / "complete.json"
FIRST = safeguard.SESSION + "T09:30:00"


def sources():
    safeguard.verify_inputs()
    storage.confirm(shadow.HERE, shadow.inputs())
    seal = OUT / "r1" / "complete.json"
    guard(
        read(seal)["inputs"]["inputs"]["artifacts/alpha/increment_plan.json"]
        == sha(contribution.PROOF)
        and read(seal)["created"][:19] < FIRST,
        "缺少已完成的原单项检验或版本不符",
    )
    return {
        "base_observation": sha(shadow.HERE / "complete.json"),
        "historical_screen": sha(seal),
        "rule": sha(contribution.PROOF),
        "script": sha(__file__),
        "policy": sha(live_panel.SIGNAL),
        "date": safeguard.SIGNAL,
    }


def choose_for(x, score, policy):
    pool = x.set_index("code", verify_integrity=True)[["industry"]].copy()
    pool["score"] = np.asarray(score, dtype=float)
    guard(np.isfinite(pool.score).all(), "单项独立观察评分缺失")
    ids = choose(pool.to_dict("index"), "score", set(), policy)
    rank = pool.sort_index().score.rank(method="first", ascending=False).astype(int)
    return x.code.isin(ids).to_numpy(), x.code.map(rank).to_numpy()


def compute(x, cat, policy, cfg):
    guard(
        not set(x) & panel.FUTURE
        and x.code.is_unique
        and len(x) > 0
        and x.signal.eq(safeguard.SIGNAL).all()
        and x.execute.eq(safeguard.SESSION).all(),
        "单项独立观察有未来字段或时钟不符",
    )
    keys = sorted(k for k, spec in cat.items() if spec["family"] != "base")
    direction = [cat[k]["direction"] for k in keys]
    values = x[keys].to_numpy(float) * np.array(direction)
    good = np.isfinite(values)
    enabled = good.sum(axis=0) >= ceil(len(x) * cfg["minimum_coverage"])
    used = good & enabled
    ranks = blend.individual(x.price.to_numpy(float), values, used, cfg["extra"])
    reference, base_rank = choose_for(x, x.price, policy)
    np.testing.assert_array_equal(reference, x.member_price)
    np.testing.assert_array_equal(base_rank, x.rank_price)
    rows = []
    summary = {}
    for i, k in enumerate(keys):
        included, order = choose_for(x, ranks[:, i], policy)
        if not enabled[i]:
            np.testing.assert_array_equal(included, reference)
            np.testing.assert_array_equal(order, base_rank)
        summary[k] = {
            "active": bool(enabled[i]),
            "used": int(used[:, i].sum()),
            "rows": len(x),
            "selected": int(included.sum()),
            "overlap": int((reference & included).sum()),
            "changed": int((order != base_rank).sum()),
        }
        rows.append(
            pd.DataFrame(
                {
                    "signal": safeguard.SIGNAL,
                    "code": x.code,
                    "factor": k,
                    "used": used[:, i],
                    "rank_price": base_rank,
                    "member_price": reference,
                    "score": ranks[:, i],
                    "rank_single": order,
                    "member_single": included,
                }
            )
        )
    return pd.concat(rows, ignore_index=True), summary


def build():
    x = pd.read_parquet(shadow.TABLE)
    arms = read(contribution.PROOF)["arms"]
    cat = design.catalog(read(training.SEARCH))
    p = read(live_panel.SIGNAL)["plan"]["policy"]
    config = read(PLAN)
    frame, detail = compute(x, cat, p, config["mix"])
    guard(
        len(x) == 300
        and sorted(detail) == sorted(arms)
        and len(arms) == 41
        and len(frame) == 12300
        and p["positions"] == 20
        and p["industry_limit"] == 4
        and not frame.duplicated(["factor", "code"]).any(),
        "单项观察范围不符",
    )
    return frame, {
        "scope": "历史结果已知后、未来开盘前，保留全部单项组合。空仓选取，等权静态观察。没有调仓、现金、成本或成交。",
        "single": detail,
        "signal": safeguard.SIGNAL,
        "entry": safeguard.SESSION,
        "weight": config["mix"]["extra"],
        "trade": False,
        "required": config["evaluation"]["minimum_coverage"],
        "due": {str(h): d for h, d in shadow.DUE.items()},
    }


def check():
    proof = storage.confirm(ROOT, sources())
    guard(proof["created"][:19] < FIRST, "事后不能补登记")
    frame, info = build()
    storage.table(TABLE, frame, True)
    storage.document(INFO, info, True)
    return frame, dict(info, created=proof["created"])


def publish():
    if not ROOT.exists():
        guard(
            now().isoformat(timespec="seconds")[:19] < FIRST, "已到首次开盘，禁止补登记"
        )
        original = sources()
        frame, info = build()
        with storage.publish(ROOT) as stage:
            storage.table(stage / TABLE.name, frame)
            storage.document(stage / INFO.name, info)
            guard(sources() == original, "登记过程中输入变化")
            storage.seal(stage, original)
            guard(read(stage / COMPLETE.name)["created"][:19] < FIRST, "已到首次开盘")
    data, info = check()
    active = sum(r["active"] for r in info["single"].values())
    print(
        f"{info['created']} · 已登记 {len(info['single'])} 个单项组合 · {active} 项有足够数据 · {len(data):,} 条排名 · 无委托"
    )
    return data, info


def outcome(x, y, threshold):
    """Only compare the two originally fixed sets, without replacements."""
    guard(
        x.code.is_unique and set(x.code) == set(y.index) and y.index.is_unique,
        "结果与单项观察股票错位",
    )
    values = y.reindex(x.code).to_numpy(float)
    result = {}
    for field in ("price", "single"):
        positions = x["member_" + field].to_numpy(bool)
        ok = positions & np.isfinite(values)
        n = int(positions.sum())
        result[field] = {
            "eligible": n,
            "used": int(ok.sum()),
            "gross": float(values[ok].mean())
            if n and ok.sum() >= ceil(n * threshold)
            else None,
        }
    guard(
        result["price"]["eligible"] == result["single"]["eligible"] > 0, "两组范围不符"
    )
    a, b = result["price"]["gross"], result["single"]["gross"]
    result["difference"] = None if a is None or b is None or not x.used.any() else b - a
    return result


def compare(key, records):
    """Read only the exact already-approved daily archive used by shadow.follow()."""
    from forward import daily

    data, info = check()
    if key not in info["single"]:
        return None
    z = data[data.factor == key]
    result = {}
    for item in records:
        if item["status"] != "observed":
            continue
        h = item["horizon"]
        guard(
            shadow.DUE[h] == item["end"]
            and item["entry"] == info["entry"]
            and now().isoformat(timespec="seconds")[:19] >= item["end"] + "T15:00:00",
            "单项观察尚未到期或时钟不符",
        )
        daily.verify(item["snapshot"])
        bars, _, meta = daily.read(item["snapshot"])
        guard(meta["sha256"] == item["checksum"], "单项对照日线不同")
        y = shadow.outcome(bars, z.code.tolist(), h)
        trial = outcome(z, pd.Series(y, index=z.code), info["required"])
        guard(trial["price"] == item["baskets"]["price"], "独立观察基线不符")
        result[h] = trial
    return info["single"][key], result


if __name__ == "__main__":
    publish()
