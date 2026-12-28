"""Track the first released figures against a fixed watchlist without extrapolating index membership."""

from collections import defaultdict

from reconcile import checked
from surprise.database import insert, query
from surprise.events import compare


def first_update(book, docs, facts, as_of):
    visible = [
        row
        for row in [*docs, *facts]
        if max(row["date"], row["observed"][:10]) <= as_of
    ]
    if not visible:
        return None
    date = min(x["date"] for x in visible)
    listed = [x for x in visible if x["date"] == date and "id" in x]
    paired = [x for x in visible if x["date"] == date and "id" not in x]
    if not listed and all(x["kind"] == "actual" for x in paired):
        # The formal release is already scored in forward_book, not a second forecast.
        return None
    row = (listed or paired)[0]
    result = {
        "code": book["code"],
        "period": book["period"],
        "id": row.get("id"),
        "date": date,
        "kind": row["kind"],
        "known_day": max(r["observed"][:10] for r in listed + paired),
        "low": None,
        "high": None,
        "direction": "unknown",
        "reason": None,
        "revision_on": None,
    }
    result["known_day"] = max(date, result["known_day"])
    revised = [
        x["date"]
        for x in visible
        if "id" in x and x["kind"].endswith("correction") and x["date"] >= date
    ]
    if revised:
        result["revision_on"] = min(revised)
    if date <= book["sealed"][:10] or "隔离" in book["state"]:
        result["reason"] = "封存时或更早已披露，隔离"
    elif not listed:
        result["reason"] = "仅有财务记录，等待原件"
    elif len(listed) > 1 or len(paired) > 1:
        result["reason"] = "同日存在多份披露"
    elif row["kind"] not in ("forecast", "flash"):
        result["reason"] = "未找到修正前的首次披露"
    elif not row["downloaded"] or row["downloaded"][:10] > as_of:
        result["reason"] = "原件尚未归档"
    elif row["state"] != "双源相符":
        result["reason"] = row["state"] or "原件待核"
    elif (
        not paired
        or paired[0]["kind"] != row["kind"]
        or not paired[0]["known_day"]
        or paired[0]["known_day"] > as_of
    ):
        result["reason"] = "同一披露日的财务记录尚不可用"
    else:
        fact = paired[0]
        checked(
            (row["low"], row["high"]) == (fact["low"], fact["high"]),
            "前瞻公告与财务数据不一致",
        )
        direction, band = compare(row["low"], row["high"], book["estimate"])
        checked(
            band == book["band"] and direction != "unknown",
            "前瞻比较边界与封存时不一致",
        )
        result.update(
            known_day=max(
                result["known_day"], row["downloaded"][:10], fact["known_day"]
            ),
            low=row["low"],
            high=row["high"],
            direction=direction,
        )
    return result


def update_frozen(db, as_of):
    docs = defaultdict(list)
    facts = defaultdict(list)
    for x in query(
        db,
        """SELECT f.id,f.code,f.period,f.date,f.kind,f.observed,
      d.observed AS downloaded,d.state,d.low,d.high FROM filings f
      JOIN forward_book b ON b.code=f.code AND b.period=f.period
      LEFT JOIN documents d ON d.id=f.id WHERE f.kind!='other' ORDER BY f.date,f.id""",
    ):
        docs[x["code"], x["period"]].append(x)
    for x in query(
        db,
        """SELECT f.* FROM financial f JOIN forward_book b
      ON b.code=f.code AND b.period=f.period ORDER BY f.date,f.kind""",
    ):
        facts[x["code"], x["period"]].append(x)
    for b in query(db, "SELECT * FROM forward_book ORDER BY period,code"):
        key = b["code"], b["period"]
        row = first_update(b, docs[key], facts[key], as_of)
        if row:
            insert(db, "forward_updates", row)
    db.commit()


def watchlist(db):
    return query(
        db,
        """WITH names AS (
        SELECT b.code,b.period,f.name,row_number() OVER (PARTITION BY b.code,b.period
            ORDER BY f.date DESC,f.kind,f.source) idx FROM forward_book b
            JOIN financial f ON b.code=f.code AND f.observed<=b.sealed
            AND f.date<=substr(b.sealed,1,10)
    ) SELECT b.*, n.name, u.id, u.kind, u.date, u.known_day, u.low, u.high,
      u.direction AS first_direction,u.reason, u.revision_on
    FROM forward_book b LEFT JOIN forward_updates u USING(code,period)
    LEFT JOIN names n ON n.code=b.code AND n.period=b.period AND n.idx=1
    ORDER BY b.period DESC,u.date DESC,b.code""",
    )
