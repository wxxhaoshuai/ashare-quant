"""How many retrospective vendor rows link to an original? No fuzzy matching or backfill."""

from collections import Counter, defaultdict
from decimal import Decimal

from reconcile import checked
from surprise import MONEY
from surprise.database import query


def mismatch(row, fact, evidence):
    """Audit timing and displayed precision independently. Neither resolves a conflict."""

    def in_bounds(k):
        decimals = max(0, -Decimal(evidence[k]).as_tuple().exponent)
        half_tick = Decimal(50 * MONEY[evidence["unit"]]) / (10**decimals)
        return abs(row[k] - fact[k]) <= half_tick

    return {
        "late": fact["known_day"] > row["date"],
        "rounding": all(in_bounds(k) for k in ("low", "high")),
    }


def trace(rows, filings):
    dates = defaultdict(list)
    periods = defaultdict(list)
    for x in filings:
        dates[x["code"], x["date"]].append(x)
        if x["period"]:
            periods[x["code"], x["kind"], x["period"]].append(x)
    counts = {k: Counter() for k in ["forecast", "flash"]}
    output = []
    for f in rows:
        code, kind, period, day = (f[k] for k in ("code", "kind", "period", "date"))
        same = dates[code, day]
        exact = [a for a in same if a["kind"] == kind and a["period"] == period]
        alt = periods[code, kind, period]
        if len(exact) > 1:
            status = "匹配多份"
        elif exact:
            state = exact[0]["state"]
            status = (
                state if state in ("双源相符", "金额冲突") else "有对应标题，金额待核"
            )
        elif same:
            status = "同日有其他记录"
        elif alt:
            status = "同报告期但披露日不同"
        else:
            status = "未找到对应标题"
        counts[kind][status] += 1
        output.append(
            {
                "kind": kind,
                "name": f["name"],
                "code": code,
                "period": period,
                "date": day,
                "known": f["known_day"],
                "observed": f["observed"],
                "status": status,
                "ids": ",".join(x["id"] for x in exact),
                "other": ",".join(x["id"] for x in (same or alt) if x not in exact),
                "states": ",".join(x["state"] or "仅目录" for x in exact),
                "source": f["source"],
                "offset": f["offset"],
            }
        )
    summary = {}
    for key, group in counts.items():
        summary[key] = {
            "n": group.total(),
            "matched": sum(
                group[x] for x in ("双源相符", "金额冲突", "有对应标题，金额待核")
            ),
            "states": dict(group),
        }
    checked(sum(v["n"] for v in summary.values()) == len(rows), "来源核对条数不符")
    return summary, output


def audit(db, filings):
    rows = query(
        db,
        """SELECT code,name,date,period,kind,known_day,observed,source,offset
           FROM financial WHERE kind IN ('forecast','flash')
           ORDER BY date DESC,code,kind,period""",
    )
    return trace(rows, filings)
