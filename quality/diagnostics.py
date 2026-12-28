"""Supplementary controls. No parameter search or change to the four strategies."""

from itertools import combinations, product
from math import comb, prod
from random import Random
from statistics import fmean, median

import numpy as np

from quality import plan
from quality.account import replay, schedule, trials
from reconcile import checked

DRAW_COUNT = 1000
COMPARISONS = ("BA", "CD")


def draws(pool, target, seed, count=DRAW_COUNT):
    """Keep exactly k submissions per intended entry date, before fills or rejections."""
    rng = Random(seed)
    keys = sorted(target)
    sets = []
    for t in keys:
        checked(t in pool, "目标日期不在随机对照组内")
        choices = pool[t]
        n = len(target[t])
        checked(
            n
            and len(set(target[t])) == n
            and set(target[t]) <= set(choices)
            and len(set(choices)) == len(choices),
            "同日对照必须是无重复子集",
        )
        sets.append((choices, n))
    total = prod(comb(len(items), n) for items, n in sets)
    mixed = sum(len(items) > n for items, n in sets)

    def selections():
        if total <= count:
            picks = [combinations(items, n) for items, n in sets]
            for selected in product(*picks):
                yield dict(zip(keys, selected, strict=True))
        else:
            # Restore the original deterministic priority after sampling without replacement.
            for _ in range(count):
                yield {
                    t: tuple(items[i] for i in sorted(rng.sample(range(len(items)), n)))
                    for t, (items, n) in zip(keys, sets, strict=True)
                }

    return total, mixed, selections()


def control(m, rows, pair, observed):
    """Only the dates and number of signals come from the AI rule."""
    checked(pair in COMPARISONS, "未知辅助对照")
    rules = plan()
    child, parent = pair
    target = schedule(m, rows, child)
    if not target or not observed["active"]:
        return None, []
    pool = schedule(m, rows, parent)
    total, mixed, candidates = draws(pool, target, rules["seed"])
    if not mixed:
        return None, []
    trial, _ = trials(m, rules)
    values = []
    for i, randomized in enumerate(candidates, 1):
        result = replay(m, rules, trial, randomized, 1)["summary"]
        checked(result["eligible"] == observed["eligible"], "抽签信号数不一致")
        values.append(
            {
                "index": i,
                "eligible": result["eligible"],
                "filled": result["filled"],
                "final_fen": result["end_fen"],
                "total": result["total"],
                "drawdown": result["drawdown"],
                "exposure": result["exposure"],
            }
        )
    checked(len(values) == min(total, DRAW_COUNT), "缺少模拟记录")
    wealth = [x["final_fen"] for x in values]
    end = observed["end_fen"]
    inferior = sum(v < end for v in wealth)
    ties = wealth.count(end)
    return {
        "draws": len(values),
        "enumerated": total <= DRAW_COUNT,
        "days": len(target),
        "mixed": mixed,
        "free": sum(len(b) for t, b in target.items() if len(b) < len(pool[t])),
        "lower": inferior,
        "tied": ties,
        "observed": observed["total"],
        "median": median(x["total"] for x in values),
        "range": np.quantile([x["total"] for x in values], [0.025, 0.975]).tolist(),
        "exposure": fmean(x["exposure"] for x in values),
        "fills": fmean(x["filled"] for x in values),
    }, values


def persistence(rows):
    """Supplementary next-year comparison, resampling the issuer rather than its filings."""
    cfg = plan()
    observed = [r for r in rows if r["next_year"]]
    grouped = {}
    for row in observed:
        k = row["code"]
        bucket = grouped.setdefault(k, [0, 0, 0, 0])
        j = 0 if "B" in row["arms"] else 2
        bucket[j] += int(row["next_year"]["higher"])
        bucket[j + 1] += 1
    if not grouped:
        return None
    arr = np.array([grouped[k] for k in sorted(grouped)])
    a, b, c, d = arr.T
    common = (b > 0) & (d > 0)

    def average(x, n):
        mask = n > 0
        return float(np.mean(x[mask] / n[mask])) if mask.any() else None

    def delta(values):
        x, n, y, m = values.T
        mask = (n > 0) & (m > 0)
        return x[mask] / n[mask] - (x[mask] + y[mask]) / (n[mask] + m[mask])

    distinct = int((b > 0).sum())
    estimate = delta(arr.sum(axis=0, keepdims=True))
    data = {
        "event_delta": float(estimate[0]) if len(estimate) else None,
        "issuers": len(grouped),
        "selected": distinct,
        "common": int(common.sum()),
        "unscreened": average(a + c, b + d),
        "screened": average(a, b),
        "rest": average(c, d),
        "paired_delta": float(np.mean(a[common] / b[common] - c[common] / d[common]))
        if common.any()
        else None,
        "later_record": sum(
            x["next_year"]["date"] != x["next_year"]["known_day"] for x in observed
        ),
        "interval": None,
    }
    if min(distinct, int((d > 0).sum())) >= 5:
        rng = np.random.default_rng(cfg["seed"])
        idx = rng.integers(len(arr), size=(cfg["bootstrap"], len(arr)))
        changes = delta(arr[idx].sum(axis=1))
        if len(changes) >= 0.95 * cfg["bootstrap"]:
            data["interval"] = np.quantile(changes, [0.025, 0.975]).round(10).tolist()
    return data
