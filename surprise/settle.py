"""Compare an already fixed forecast with the ex-post net profit. Never feeds an event."""

from collections import Counter, defaultdict

from reconcile import checked
from surprise.database import insert, query
from surprise.events import compare


def settle(db, as_of):
    grouped = defaultdict(Counter)
    rows = query(
        db,
        """
        SELECT e.key,e.mode,e.date,e.expected,e.direction,e.low,e.high,e.member,
               f.source,f.offset,f.date AS reported,f.known_day,f.low AS actual
        FROM events e LEFT JOIN financial f
           ON f.code=e.code AND f.period=e.period AND f.kind='actual'
        WHERE e.eligible AND e.mode IN ('analyst','statistical','flash')
        ORDER BY e.key""",
    )
    for row in rows:
        g = grouped[row["mode"]]
        if row["member"]:
            g["eligible"] += 1
        if (
            not row["known_day"]
            or row["actual"] is None
            or row["known_day"] > as_of
            or row["reported"] <= row["date"]
        ):
            continue
        direction, _ = compare(row["actual"], row["actual"], row["expected"])
        checked(direction not in ("unknown", "mixed"), "财报缺少可比口径")
        inside = int(row["low"] <= row["actual"] <= row["high"])
        insert(
            db,
            "settlements",
            {
                "event_key": row["key"],
                "source": row["source"],
                "offset": row["offset"],
                "date": row["reported"],
                "available": row["known_day"],
                "actual": row["actual"],
                "within_range": inside,
                "direction": direction,
            },
        )
        if row["member"]:
            g["n"] += 1
            g["within"] += inside
            if row["direction"] in ("above", "below"):
                g[row["direction"]] += 1
                g[row["direction"] + "_kept"] += int(direction == row["direction"])
    db.commit()
    return {mode: dict(counts) for mode, counts in grouped.items()}
