"""Rank tests and portfolio comparisons on the same dates as R1, with shared multiplicity."""

from math import ceil

import numpy as np
import pandas as pd

from alpha import contribution, diagnostics, validation
from alpha.common import guard, read
from p0 import DATES, R1, stability


def rank_test(x, y, catalog, cfg):
    """76 hypotheses (49 previously published and all new ones) in each period."""
    old = read(R1 / "summary.json")["catalog"]
    previous = pd.read_parquet(R1 / "weekly.parquet")
    previous = previous.loc[previous.epoch.isin(DATES)]
    order = previous.factor.unique().tolist()
    guard(set(order) == set(old) and not set(old) & set(catalog), "旧假设缺失或混用")
    all_cat = {**{k: old[k] for k in order}, **catalog}
    choose = x.epoch.isin(DATES)
    frame = x[choose].reset_index(drop=True)
    target = y[choose].reset_index(drop=True)
    current = validation.weekly(frame, target, catalog, cfg)
    fixed = ["epoch", "horizon", "signal", "execute", "end", "size", "endpoints"]
    original = previous[fixed].drop_duplicates().sort_values(fixed, ignore_index=True)
    repeat = current[fixed].drop_duplicates().sort_values(fixed, ignore_index=True)
    pd.testing.assert_frame_equal(original, repeat, check_dtype=False)
    group = pd.concat([previous, current], ignore_index=True)
    guard(
        len(group) == len(original) * len(all_cat)
        and not group.duplicated(["signal", "factor", "horizon"]).any(),
        "跨轮排序统计不完整",
    )
    proof = validation.summarize(group, all_cat, cfg)
    # Keep every previous interval in the archive, but never replace earlier decisions.
    proof["joint_names"] = list(all_cat)
    proof["new_passed"] = [n for n in catalog if proof["checks"][n]["pass"]]
    proof["nonoverlap"] = diagnostics.nonoverlap(current)
    proof["direct"] = diagnostics.neutralization(frame, target, catalog, current, cfg)
    return proof, current


def neighborhood(x, cat):
    """Proximity to earlier signals on paired observations, never across stocks in time."""
    old = read(R1 / "summary.json")["catalog"]
    z = pd.read_parquet(R1 / "factors.parquet", columns=["signal", "code", *old])
    guard(z[["signal", "code"]].equals(x[["signal", "code"]]), "旧因子键不符")
    names = [*old, "price", *cat]
    a = z[list(old)].mul([a["direction"] for a in old.values()], axis=1)
    a["price"] = x.price
    a[list(cat)] = x[list(cat)].mul([r["direction"] for r in cat.values()], axis=1)
    out = {}
    for e in DATES:
        weekly = []
        for ix in x[x.epoch == e].groupby("signal").groups.values():
            q = a.loc[ix, names]
            need = max(100, ceil(0.8 * len(ix)))
            weekly.append(
                q.corr(method="spearman", min_periods=need)
                .loc[list(cat), [*old, "price"]]
                .to_numpy()
            )
        matrix = np.stack(weekly)
        n = np.isfinite(matrix).sum(0)
        avg = np.divide(
            np.nansum(matrix, axis=0),
            n,
            out=np.full_like(matrix[0], np.nan),
            where=n >= 60,
        )
        out[e] = {}
        for j, k in enumerate(cat):
            r = avg[j]
            b = None
            if np.isfinite(r[:-1]).any():
                q = int(np.nanargmax(np.abs(r[:-1])))
                b = {
                    "factor": names[q],
                    "name": old[names[q]]["name"],
                    "value": float(r[q]),
                    "weeks": int(n[j, q]),
                }
            out[e][k] = {"old": b, "base": float(r[-1]) if np.isfinite(r[-1]) else None}
    return out


def calendar_comparisons(new, ids):
    """Combine the two rounds using their own locked baseline. One price series only."""
    old = read(R1 / "ledgers/summary.json")
    supplement = read(R1 / "increment_ledgers/summary.json")
    old_ids = read(R1 / "summary.json")["increments"]["arms"]
    mixtures = {k: k for k in old["inputs"]["arms"] if k != "price"}
    guard(
        len(old_ids) == 41
        and len(mixtures) == 5
        and len(set(ids) | set(old_ids) | set(mixtures)) == len(ids) + 46,
        "重复试验或旧试验遗漏",
    )
    actual = [v for v in new["accounts"] if v["arm"] == "price"]
    for archive in (old, supplement):
        guard(
            actual == [v for v in archive["accounts"] if v["arm"] == "price"],
            "旧版基线账户不一致",
        )
    for e in DATES:
        current = new["nav"][e]
        times, values = contribution.weekly_logs(current, ids)
        for archive, items in ((old, mixtures), (supplement, old_ids)):
            nav = archive["nav"][e]
            guard(
                nav["dates"] == current["dates"]
                and nav["arms"]["price"] == current["arms"]["price"],
                "基准日历或资产净值变化",
            )
            days, past = contribution.weekly_logs(nav, items)
            guard(times == days and not set(past) & set(values), "复核日历不符")
            values.update(past)
        guard(len(values) == 2 * (len(ids) + 46), "增量校正列数变化")
        yield e, times, values


def bounds(matrix, cfg, seed):
    cal = []
    limits = {}
    for size in cfg["block_weeks"]:
        a, b, se, meta = validation.bootstrap(matrix, size, cfg, seed + size)
        cal.append(meta)
        limits[size] = np.column_stack([a, b, se])
    return limits, cal


def gate(row):
    return bool(
        row["net_fen"] > 0
        and row["vs_price"] > 0
        and row["open_within"]
        and row["upper_within"]
    )


def score_accounts(book, stats, ids, rank, cfg):
    extras, annual, stress = stability.review(book, ids)
    lookup = {(r["arm"], r["sample"], r["scenario"]): r for r in book["accounts"]}
    guard(len(lookup) == 6 * (len(ids) + 1) == len(book["accounts"]), "账户表有误")
    inverse = {v: k for k, v in ids.items()}
    checks = {
        k: {
            "periods": {},
            "ordering": rank["checks"][k]["pass"],
            "issues": rank["checks"][k]["issues"].copy(),
            **extras[k],
        }
        for k in ids
    }
    validation_records = []
    calendar = {}
    paths = []
    for i, (e, times, values) in enumerate(calendar_comparisons(book, ids)):
        names = list(values)
        z = np.column_stack([values[k] for k in names])
        guard(
            np.isfinite(z).all()
            and (len(times), len(names)) == ((152 if e == "validation" else 101), 146),
            "自然周估值路径不完整",
        )
        limits, cal = bounds(z, cfg["method"], cfg["return_seeds"][i])
        calendar[e] = cal
        for j, (k, mode) in enumerate(names):
            values_j = z[:, j]
            item = {
                "sample": e,
                "factor": k,
                "mode": mode,
                "current": k in ids,
                "weeks": len(times),
                "mean": float(values_j.mean()),
            }
            for size, result in limits.items():
                for label, v in zip(("lower", "upper", "se"), result[j], strict=True):
                    item[label + str(size)] = float(v) if np.isfinite(v) else None
            validation_records.append(item)
            paths.append(
                pd.DataFrame(
                    {
                        "week": times,
                        "sample": e,
                        "factor": k,
                        "mode": mode,
                        "log_increment": values_j,
                    }
                )
            )
            if k not in ids:
                continue
            section = checks[k]["periods"].setdefault(e, {})
            u = stats[(stats.epoch == e) & (stats.factor == k)]
            guard(
                u.signal.is_unique
                and len(u) == (152 if e == "validation" else 100)
                and u.arm.eq(ids[k]).all(),
                "启用周统计异常",
            )
            active = int(u.active.sum())
            section.update(
                weeks=len(u),
                active=active,
                used=int(u.used.sum()),
                coverage=active >= ceil(len(u) * cfg["mixing"]["minimum_coverage"]),
            )
            base = lookup["price", e, mode]
            row = lookup[ids[k], e, mode]
            guard(
                abs(values_j.sum() - np.log(row["end_fen"] / base["end_fen"])) < 1e-11,
                "周收益无法复原累计增量",
            )
            section[mode] = {
                "account": gate(row),
                "ci": all(result[j, 0] > 0 for result in limits.values()),
                "test": item,
            }
    for k, v in checks.items():
        v["coverage"] = all(w["coverage"] for w in v["periods"].values())
        v["net"] = all(
            w[mode]["account"]
            for w in v["periods"].values()
            for mode in contribution.MODES
        )
        v["increment"] = all(
            w[mode]["ci"] for w in v["periods"].values() for mode in contribution.MODES
        )
        v["account"] = v["coverage"] and v["net"]
        v["joint"] = v["ordering"] and v["account"] and v["increment"]
        v["stable"] = v["joint"] and v["stable_extra"]
        for e, w in v["periods"].items():
            if not w["coverage"]:
                v["issues"].append([e, "fallback"])
            for mode in contribution.MODES:
                s = w[mode]
                if not s["account"]:
                    v["issues"].append([e, mode, "account"])
                if not s["ci"]:
                    v["issues"].append([e, mode, "lower"])
        for flag in ("prefunded", "drop_week"):
            if not v[flag]:
                v["issues"].append([flag])
        for flag in ("winning_years", "positive_years"):
            if v[flag] < 4:
                v["issues"].append([flag])
    contribution_fields = []
    for (arm, e, mode), row in lookup.items():
        change = contribution.difference(row, lookup["price", e, mode])
        contribution_fields.append(
            {"factor": inverse.get(arm, "price"), "sample": e, "mode": mode, **change}
        )
    return {"calendar": calendar, "checks": checks}, {
        "annual": annual,
        "stress": stress,
        "return_tests": pd.DataFrame(validation_records),
        "return_weeks": pd.concat(paths, ignore_index=True),
        "attribution": pd.DataFrame(contribution_fields),
    }
