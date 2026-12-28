"""One frozen forward research observation. Never sends scores to a paper account."""

import numpy as np
import pandas as pd

from alpha import OUT, PLAN, ROOT, blend, endpoint, observed, storage, training
from alpha import safeguard as safe
from alpha.common import guard, read, sha
from alpha.panel import FUTURE, PROTOCOL
from forward.clock_cn import now, shift

HERE = OUT / "observation"
TABLE = HERE / "scores.parquet"
DETAIL = HERE / "detail.json"
DUE = {h: shift(safe.SESSION, h) for h in (5, 20)}
SOURCES = (
    "common",
    "blend",
    "endpoint",
    "daily",
    "design",
    "funding",
    "observed",
    "shadow",
    "live_panel",
    "symbolic",
    "intraday",
    "minute_source",
    "minute_factors",
    "panel",
    "safeguard",
    "storage",
)


def inputs():
    return {
        **storage.versions(SOURCES),
        "record": sha(training.RECORD),
        "search": sha(training.SEARCH),
        "protocol": sha(PROTOCOL),
    }


def prepare(*, deep=False):
    from forward.strategy import choose

    x, cat, source = observed.forward_slice(deep=deep)
    score, coverage = blend.scores(x, cat, read(PLAN)["mix"])
    origin = source["origin"]
    plan = read(ROOT / f"artifacts/forward/signals/{safe.SIGNAL}.json")["plan"]
    stocks = plan["stocks"]
    policy = plan["policy"]
    im = score.set_index("code")[["industry", *blend.ARMS]].to_dict("index")
    ref = origin["price_selected"]
    guard(
        len(x) == 300
        and len(ref) == 20
        and x.signal.eq(safe.SIGNAL).all()
        and x.execute.eq(safe.SESSION).all()
        and set(x.code) == set(stocks),
        "旁路范围不符",
    )
    merged = x.copy()
    merged["name"] = x.code.map({k: r["name"] for k, r in stocks.items()})
    guard(merged.name.notna().all(), "公司名称缺失")
    overlap = {}
    for arm in blend.ARMS:
        selected = choose(im, arm, set(), policy)
        if arm == "price":
            guard(selected == ref, "原价量名单未复现")
        else:
            merged[arm] = score[arm]
        ordered = sorted(im, key=lambda c: (-im[c][arm], c))
        merged["rank_" + arm] = x.code.map(
            {code: i for i, code in enumerate(ordered, 1)}
        )
        merged["member_" + arm] = x.code.isin(selected)
        overlap[arm] = len(set(ref) & set(selected))
    # As-of descriptive counts, never inferred trades.
    old = pd.DataFrame([stocks[c] for c in x.code])
    np.testing.assert_allclose(
        x.f_fraction,
        old.buy_share.to_numpy(float),
        rtol=1e-13,
        atol=1e-15,
        equal_nan=True,
    )
    guard(
        np.array_equal(
            x._credit_alert.to_numpy(bool), old.balance_alert.to_numpy(bool)
        ),
        "原融资核对警报不一致",
    )
    merged["pressure"] = old.label.to_numpy()
    merged["participation"] = old.financing.to_numpy()
    both = (merged.pressure == 1) & (merged.participation == 1)
    proof = both & merged.f_balance.notna() & (merged.f_balance > 0)
    control = {
        "pressure": int((merged.pressure == 1).sum()),
        "participation": int((merged.participation == 1).sum()),
        "both": int(both.sum()),
        "alert": int((both & merged._credit_alert).sum()),
        "positive_balance": int(proof.sum()),
        "same_day_flow_up": int(
            (both & (merged.m_flow > 0) & (merged.m_tail_flow > 0)).sum()
        ),
    }
    guard(
        not set(merged) & (FUTURE | {"order", "shares"}),
        "旁路不应含结果或委托",
    )
    return merged, {
        "inputs": source,
        "reference_overlap": overlap,
        "coverage": coverage.to_dict("records"),
        "pressure": control,
        "due": {str(k): v for k, v in DUE.items()},
        "factors": len(cat),
        "date": safe.SIGNAL,
        "entry": safe.SESSION,
        "observed_only": True,
        "trade": False,
    }


def run(verify=False):
    safe.verify_inputs()
    endpoint.rationale()
    dependencies = inputs()
    if verify or HERE.exists():
        prior = storage.confirm(HERE, dependencies)
        x, detail = prepare(deep=verify)
        storage.table(TABLE, x, True)
        storage.document(DETAIL, detail, True)
        return detail, prior
    x, detail = prepare()
    guard(
        now().isoformat(timespec="seconds")[:19] < safe.SESSION + "T09:30:00",
        "错过计划观察日，不能追溯封存成前瞻信号",
    )
    with storage.publish(HERE) as folder:
        storage.table(folder / TABLE.name, x)
        storage.document(folder / DETAIL.name, detail)
        storage.seal(folder, dependencies)
    return detail, storage.confirm(HERE, dependencies)


def outcome(bars, codes, h):
    """Unfunded open-to-open label. No fill or slippage inference from daily data."""
    dates = [shift(safe.SESSION, i) for i in range(h + 1)]
    scope = bars[bars.date.isin(dates) & bars.code.isin(codes)]
    guard(
        not scope.duplicated(["code", "date"]).any() and set(scope.date) == set(dates),
        "观察行情重复或缺整日",
    )
    frame = scope.set_index(["code", "date"]).reindex(
        pd.MultiIndex.from_product([codes, dates], names=["code", "date"])
    )

    def matrix(key):
        return frame[key].to_numpy(float, na_value=np.nan).reshape(len(codes), h + 1)

    o, c, prev, active = [
        matrix(k) for k in ("open", "close", "preclose", "open_active")
    ]
    good = (
        (active[:, 0] == 1)
        & (active[:, -1] == 1)
        & (o[:, 0] > 0)
        & (o[:, -1] > 0)
        & (c[:, :-1] > 0).all(1)
        & (prev[:, 1:] > 0).all(1)
    )
    st = matrix("isST")
    for i in np.flatnonzero(good):
        for k, buy in ((0, True), (-1, False)):
            if endpoint.reason(codes[i], dates[k], o[i, k], prev[i, k], st[i, k], buy):
                good[i] = False
                break
    y = np.full(len(codes), np.nan)
    adj = (c[good, :-1] / prev[good, 1:]).prod(1)
    y[good] = o[good, -1] / o[good, 0] * adj - 1
    guard(np.isfinite(y[good]).all() and np.all(y[good] > -1), "观察收益异常")
    return y


def follow():
    """Read a later, fully verified close archive if one exists. Missing stays pending."""
    from alpha import design, validation
    from forward import daily

    safe.verify_inputs()
    saved = storage.confirm(HERE, inputs())
    guard(saved["created"][:19] < safe.SESSION + "T09:30:00", "记录并非事前留档")
    scores = pd.read_parquet(TABLE)
    cat = design.catalog(read(training.SEARCH))
    cfg = read(PLAN)["evaluation"]
    result = []
    ts = now().isoformat(timespec="seconds")
    for h, day in DUE.items():
        row = {
            "horizon": h,
            "entry": safe.SESSION,
            "end": day,
            "status": "pending",
            "used": 0,
            "rank_ic": None,
            "baskets": None,
        }
        result.append(row)
        if ts[:19] < day + "T15:00:00":
            continue
        candidates = sorted(
            p.parent.name
            for p in daily.BASE.glob("????-??-??/manifest.json")
            if day <= p.parent.name <= ts[:10]
            and p.parent.name + "T15:00:00" <= ts[:19]
        )
        required = {shift(safe.SESSION, i) for i in range(h + 1)}
        for archive in candidates:
            daily.verify(archive)
            bars, _, source = daily.read(archive)
            if required.issubset(set(source["days"])):
                break
        else:
            row["status"] = "need_snapshot"
            continue
        y = outcome(bars, scores.code.tolist(), h)
        ok = np.isfinite(y)
        stats = validation.cross(
            scores[list(cat)].to_numpy(float) * [v["direction"] for v in cat.values()],
            y,
            scores.industry.to_numpy(str),
            scores[validation.CONTROLS].to_numpy(float),
            cfg,
        )
        detail = {}
        for arm in blend.ARMS:
            members = scores["member_" + arm].to_numpy(bool)
            good = members & ok
            detail[arm] = {
                "eligible": int(members.sum()),
                "used": int(good.sum()),
                "gross": float(y[good].mean())
                if members.any()
                and good.sum() >= cfg["minimum_coverage"] * members.sum()
                else None,
            }
        row.update(
            status="observed"
            if ok.sum() >= cfg["minimum_coverage"] * len(scores)
            else "insufficient",
            used=int(ok.sum()),
            eligible=len(scores),
            paired={k: int(n) for k, n in zip(cat, stats["partial_n"], strict=True)},
            rank_ic={
                k: (float(r) if np.isfinite(r) else None)
                for k, r in zip(cat, stats["residual"], strict=True)
            },
            baskets=detail,
            snapshot=archive,
            checksum=source["sha256"],
        )
    return result
