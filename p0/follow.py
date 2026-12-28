"""Read the pre-open observation and the first verified daily archive only."""

from math import ceil

import numpy as np
import pandas as pd

from alpha import extra_watch, safeguard, shadow, validation
from alpha.common import guard, read
from forward import daily
from forward.clock_cn import shift
from p0 import WATCH, freeze

_METHOD = (
    "按封存的两组各20只股票，计算入场开盘至到期开盘的复权等权毛收益。"
    "调出后缺行情、停牌或端点交易方向受限的股票留空，不补位，缺失代码列在各组明细中。"
    "全池须至少240只可观察，每组须至少16只才报告该组收益，"
    "两组都达标且因子已启用才报告组间差。"
    "秩相关按预设方向，控制行业、原价量、成交额、动量、波动和换手，"
    "配对数为控制变量齐全且行业至少3只的样本数，至少240只才计算。"
    "仅作静态观察，未计成本，不推断实际成交。"
)


def _frozen():
    locked = freeze.protocol()
    freeze.watch_check()
    summary = read(WATCH / "summary.json")
    x = pd.read_parquet(WATCH / "stocks.parquet")
    members = pd.read_parquet(WATCH / "members.parquet")
    keys, cfg = locked["order"], locked["plan"]["method"]
    guard(
        len(keys) == 27
        and keys == summary["order"]
        and set(keys)
        == set(summary["items"])
        == set(locked["catalog"])
        == set(members.factor)
        and cfg["minimum_coverage"]
        == locked["plan"]["mixing"]["minimum_coverage"]
        == 0.8
        and summary["clock"] == safeguard.SIGNAL
        and summary["entry"] == safeguard.SESSION
        and summary["trade"] is False
        and len(x) == 300
        and x.code.is_unique
        and x.signal.eq(safeguard.SIGNAL).all()
        and x.execute.eq(safeguard.SESSION).all()
        and members.signal.eq(safeguard.SIGNAL).all()
        and len(members) == len(x) * len(keys)
        and not members.duplicated(["factor", "code"]).any(),
        "前瞻观察范围、时钟、覆盖规则或封存名单不符",
    )
    groups = {}
    for k in keys:
        g = members[members.factor == k].set_index("code").reindex(x.code).reset_index()
        info = summary["items"][k]
        valid = np.isfinite(x[k].to_numpy(float))
        active = valid.sum() >= ceil(len(x) * cfg["minimum_coverage"])
        guard(
            g[["used", "member_single", "member_price"]].notna().all().all()
            and np.array_equal(g.member_price, x.member_price)
            and g.member_price.sum() == g.member_single.sum() == info["selected"] == 20
            and info["active"] == active
            and np.array_equal(g.used, valid & active)
            and info["used"] == g.used.sum()
            and (active or g.member_price.equals(g.member_single)),
            "启用状态、基准或原20只名单不符 " + k,
        )
        groups[k] = g
    directions = [locked["catalog"][k]["direction"] for k in keys]
    return x, groups, directions, cfg


def _snapshot(record, x):
    """Re-read exactly the verified archive selected by shadow.follow()."""
    day, h = record["snapshot"], record["horizon"]
    now = shadow.now().isoformat(timespec="seconds")[:19]
    guard(record["end"] <= day and day + "T15:00:00" <= now, "观察未到期或行情日期超界")
    proof = daily.verify(day)
    bars, _, meta = daily.read(day)
    required = {shift(safeguard.SESSION, i) for i in range(h + 1)}
    guard(
        meta["day"] == day
        and proof["sha256"] == meta["sha256"] == record["checksum"]
        and required.issubset(meta["days"]),
        "前瞻行情校验失败，快照日期、指纹或交易日与原观察不符",
    )
    y = shadow.outcome(bars, x.code.tolist(), h)
    guard(
        len(y) == len(x) == record["eligible"]
        and int(np.isfinite(y).sum()) == record["used"],
        "前瞻行情可观察股票数与原观察不符",
    )
    return y


def _empty(record, groups):
    status = record["status"]
    reason = {"pending": "尚未到期", "need_snapshot": "到期后尚缺完整日线快照"}.get(
        status, ""
    )
    items = {}
    for k, g in groups.items():
        items[k] = {
            "active": bool(g.used.any()),
            "eligible": int(g.member_single.sum()),
            "base_eligible": int(g.member_price.sum()),
            "used": None,
            "base_used": None,
            "gross": None,
            "base_gross": None,
            "difference": None,
            "rank_ic": None,
            "paired": None,
            "missing": None,
            "base_missing": None,
            "reason": reason,
        }
    return {
        "horizon": record["horizon"],
        "entry": record["entry"],
        "end": record["end"],
        "status": status,
        "eligible": 300,
        "used": None,
        "snapshot": None,
        "checksum": None,
        "missing": None,
        "method": _METHOD,
        "items": items,
    }


def _observed(record, x, groups, directions, cfg, row):
    y = _snapshot(record, x)
    ok = np.isfinite(y)
    threshold = cfg["minimum_coverage"]
    enough = ok.sum() >= ceil(len(x) * threshold)
    guard(enough == (record["status"] == "observed"), "全池覆盖与观察状态不符")
    row.update(
        used=int(ok.sum()),
        missing=x.code[~ok].tolist(),
        snapshot=record["snapshot"],
        checksum=record["checksum"],
    )
    scores = x[list(groups)].to_numpy(float) * directions
    industry = x.industry.to_numpy(str)
    controls = x[validation.CONTROLS].to_numpy(float)
    stats = validation.cross(scores, y, industry, controls, cfg)
    usable = ok & np.isfinite(controls).all(axis=1)
    minimum = max(cfg["minimum_names"], ceil(len(x) * threshold))
    indexed = pd.Series(y, index=x.code)
    for i, (k, g) in enumerate(groups.items()):
        result = extra_watch.outcome(g, indexed, threshold)
        base, own = result["price"], result["single"]
        guard(base == record["baskets"]["price"], "前瞻原价量名单或收益与核验档不符")
        item = row["items"][k]
        # cross() skips the control pass below its coverage floor. Count the
        # usable industry peers anyway, without reporting a correlation.
        peers = industry[usable & np.isfinite(scores[:, i])]
        counts = np.unique(peers, return_counts=True)[1]
        paired = int(counts[counts >= 3].sum())
        guard(
            stats["paired"][i] < minimum or paired == stats["partial_n"][i],
            "控制后配对数量与原秩相关检验不符",
        )
        item.update(
            used=own["used"],
            base_used=base["used"],
            missing=g.code[g.member_single & ~ok].tolist(),
            base_missing=g.code[g.member_price & ~ok].tolist(),
            paired=paired,
        )
        if enough:
            item.update(gross=own["gross"], base_gross=base["gross"])
            if item["active"]:
                item["difference"] = result["difference"]
                ic = stats["residual"][i]
                if paired >= minimum and np.isfinite(ic):
                    item["rank_ic"] = float(ic)
        reasons = []
        if not enough:
            reasons.append("全池可观察不足240只")
        if not item["active"]:
            reasons.append("未启用，沿用原价量名单")
        if own["gross"] is None:
            reasons.append("观察组可观察不足16只")
        if base["gross"] is None:
            reasons.append("原价量组可观察不足16只")
        if enough and item["active"] and item["rank_ic"] is None:
            reasons.append("控制后配对不足或残差无变异")
        item["reason"] = "，".join(reasons)


def follow():
    """Return five- and twenty-session rows without collecting or persisting data."""
    x, groups, directions, cfg = _frozen()
    records = shadow.follow()
    guard([r["horizon"] for r in records] == [5, 20], "前瞻观察期限不全或重复")
    result = []
    for record in records:
        guard(
            record["entry"] == safeguard.SESSION
            and record["end"] == shadow.DUE[record["horizon"]]
            and record["status"]
            in {"pending", "need_snapshot", "observed", "insufficient"},
            "前瞻观察日期或状态不符",
        )
        row = _empty(record, groups)
        if record["status"] in ("observed", "insufficient"):
            _observed(record, x, groups, directions, cfg, row)
        result.append(row)
    return result
