"""A separate, manually reviewed basket from a single public-data snapshot."""

import numpy as np
import pandas as pd

from adapt import ARMS, PANEL, lock
from alpha import safeguard, shadow
from alpha.common import guard, read
from p0.follow import _snapshot


def locked():
    lock.inputs()
    x = pd.read_parquet(PANEL / "raw.parquet")
    x = x.loc[x["sample"].eq("snapshot")].reset_index(drop=True)
    w = pd.read_parquet(PANEL / "watch.parquet")
    guard(
        x.signal.eq(safeguard.SIGNAL).all()
        and x.execute.eq("").all()
        and len(x) == x.code.nunique() == 300
        and w.signal.eq(safeguard.SIGNAL).all()
        and set(w.arm) == set(ARMS)
        and len(w) == 300 * len(ARMS)
        and read(PANEL / "complete.json")["created"][:19] < lock.OPEN,
        "未按时封存完整观察",
    )
    groups = {}
    for k in ARMS:
        a = w[w.arm == k].reset_index(drop=True)
        guard(
            a.code.equals(x.code)
            and a.member.sum() == 20
            and (a["rank"].gt(0) == a.member).all()
            and sorted(a.loc[a.member, "rank"]) == list(range(1, 21)),
            "静态观察错位",
        )
        groups[k] = a.member.to_numpy(bool)
    control = pd.read_parquet(shadow.TABLE).set_index("code").reindex(x.code)
    guard(
        control.member_price.notna().all()
        and np.array_equal(control.member_price.to_numpy(), groups["price"]),
        "原价量名单不同",
    )
    return x, groups


def status(frame, groups, record):
    h = record["horizon"]
    guard(
        h in shadow.DUE
        and record["end"] == shadow.DUE[h]
        and record["entry"] == safeguard.SESSION
        and record["status"]
        in ("pending", "need_snapshot", "observed", "insufficient"),
        "观察日期或状态未知",
    )
    result = {k: record[k] for k in ("entry", "end", "horizon", "status")}
    result.update(
        eligible=len(frame),
        used=None,
        missing=None,
        snapshot=None,
        checksum=None,
        trade=False,
        method="事前固定名单的开盘至开盘等权毛收益，未计费用、仓位与成交。",
        baskets={},
    )
    complete = record["status"] in ("observed", "insufficient")
    if complete:
        y = _snapshot(record, frame)
        valid = np.isfinite(y)
        guard(
            len(y) == 300
            and (int(valid.sum()) >= 240) == (record["status"] == "observed"),
            "静态观察覆盖不符",
        )
        result.update(
            used=int(valid.sum()),
            missing=frame.code[~valid].tolist(),
            snapshot=record["snapshot"],
            checksum=record["checksum"],
        )
    for k, mask in groups.items():
        guard(
            len(mask) == len(frame) and mask.dtype == bool and mask.sum() == 20,
            "选股数量不符",
        )
        r = result["baskets"][k] = {
            "eligible": 20,
            "used": None,
            "gross": None,
            "missing": None,
            "vs_price": None,
            "vs_equal": None,
        }
        if complete:
            ok = mask & valid
            r.update(used=int(ok.sum()), missing=frame.code[mask & ~valid].tolist())
            if int(ok.sum()) >= 16 and record["status"] == "observed":
                r["gross"] = float(y[ok].mean())
    for r in result["baskets"].values():
        for base in ("price", "equal"):
            ref = result["baskets"][base]["gross"]
            if ref is not None and r["gross"] is not None:
                r["vs_" + base] = r["gross"] - ref
    return result


def follow():
    x, groups = locked()
    events = shadow.follow()
    guard([e["horizon"] for e in events] == [5, 20], "观察时钟不全")
    return [status(x, groups, record) for record in events]
