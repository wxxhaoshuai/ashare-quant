"""Shorter periods of each continuous path. Years do not restart from cash."""

from collections import defaultdict

from alpha.common import guard


def annual(row, nav):
    initial = row["start_fen"]
    dates = nav["dates"]
    curve = nav["arms"][row["arm"]][row["scenario"]]
    guard(
        dates == sorted(set(dates))
        and len(curve) == len(dates)
        and curve[0] == initial
        and dates[0] == row["anchor"]
        and dates[1] == row["first"]
        and dates[-1] == row["last"]
        and curve[-1] == row["end_fen"],
        "连续账户年初年末不符",
    )
    dates_by_year = defaultdict(list)
    for i, day in enumerate(dates[1:], 1):
        dates_by_year[day[:4]].append(i)
    detail = row["pnl"]["by_year"]
    guard([v["year"] for v in detail] == list(dates_by_year), "年度归因日期缺失")
    result = []
    for raw in detail:
        v = dates_by_year[raw["year"]]
        start, end = curve[v[0] - 1], curve[v[-1]]
        guard(
            start > 0
            and end > 0
            and raw["start_fen"] == start
            and raw["end_fen"] == end
            and raw["net_fen"] == end - start
            and raw["price_fen"] + raw["dividend_fen"] - raw["cost_fen"] == end - start,
            "年度盈亏与逐日权益不符",
        )
        result.append(
            {
                **raw,
                "first": dates[v[0]],
                "last": dates[v[-1]],
                "total": (end - start) / start,
            }
        )
    for name in ["net_fen", "cost_fen"]:
        guard(sum(x[name] for x in result) == row[name], "累计金额与分年汇总不符")
    return result


def tables(primary, supplement, increments, labels):
    """Return 47 distinct continuous series by fee assumption; baseline appears once."""
    values = defaultdict(list)
    ids = {a: k for k, a in increments["arms"].items()}
    modes = ["standard", "double", "prefunded"]
    for book in [primary, supplement]:
        for r in book["accounts"]:
            arm = r["arm"]
            code = ids.get(arm, arm)
            period = r["sample"]
            mode = r["scenario"]
            data = annual(r, book["nav"][period])
            if book is supplement and arm == "price":
                guard(values[arm, period, mode] == data, "两组年度基线不同")
                continue
            guard((code, period, mode) not in values, "重复年度账本")
            values[code, period, mode] = data
    names = [*labels, *increments["arms"]]
    rows = []
    for code in names:
        for sample in ["validation", "recent"]:
            for mode in modes:
                base = values["price", sample, mode]
                segment = values[code, sample, mode]
                guard(base and segment, "年度账户缺失")
                for a, b in zip(segment, base, strict=True):
                    guard(
                        a["first"] == b["first"] and a["last"] == b["last"],
                        "年度基准日期不符",
                    )
                    rows.append(
                        {
                            **a,
                            "key": code,
                            "sample": sample,
                            "mode": mode,
                            "price": b["total"],
                            "difference": a["total"] - b["total"],
                        }
                    )
    guard(len(rows) == 705 and len(values) == 282, "年度分解范围有误")
    return rows
