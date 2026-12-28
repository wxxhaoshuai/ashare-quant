"""Attach pre-event information only, after the forecast and all comparisons are fixed."""

from bisect import bisect_left
from datetime import date

from features import Market, weekly_indices
from growth.design import load
from growth.inputs import historical_sectors
from ingest import DATA, ROOT, sha
from reconcile import checked
from regime import RULES
from regime.analysis import NAMES
from regime.state import observe
from regime.study import read as regime_result
from rotation import PLAN
from rotation.factors import build
from rotation.study import read as rotation_result
from surprise.database import insert, query
from universe import identifier


def previous(signals, day):
    ix = bisect_left(signals, day) - 1
    if ix < 0 or (date.fromisoformat(day) - date.fromisoformat(signals[ix])).days > 14:
        return None
    return signals[ix]


def annotate(db):
    # Never use a future-outcome/diagnostic field from the completed studies.
    states = {r["signal"]: r["state"] for r in regime_result()["weeks"]}
    sectors = {r["signal"]: r for r in rotation_result()["history"]}
    checked(states.keys() == sectors.keys(), "市场状态和行业周历不一致")
    m = Market("all")
    manifest = load(DATA / "growth/manifest.json")
    paths = []
    for name, ref in manifest["inputs"].items():
        if name.startswith("data/growth/sectors/") and name.endswith(".parquet"):
            checked(sha(ROOT / name) == ref, "历史行业快照发生改变")
            paths.append(ROOT / name)
    m.sectors.update(historical_sectors(paths))
    rules = load(RULES)
    plan = load(PLAN)
    for t in weekly_indices(m.days):
        d = m.days[t]
        if d <= "2024-12-31":
            continue
        states[d] = observe(m, d, rules)["state"]
        sectors[d] = build(m, d, plan)[0]
    signals = sorted(states)
    ranks = {d: {x["name"]: x["rank"] for x in r["rows"]} for d, r in sectors.items()}
    n = 0
    ranked = 0
    rows = query(db, "SELECT key,date,code FROM events WHERE member=1 ORDER BY key")
    for ev in rows:
        day = previous(signals, ev["date"])
        if not day:
            continue
        vintage = sectors[day]["industry_date"]
        checked(vintage < day < ev["date"], "产业或市场信号不是公告前的已知值")
        code = identifier(ev["code"])
        sector = (
            m.sectors[vintage].get(code)
            if code in m.universe.members(day, day)
            else None
        )
        rank = ranks[day].get(sector)
        count = len(ranks[day])
        insert(
            db,
            "event_context",
            {
                "event_key": ev["key"],
                "signal": day,
                "state": NAMES[states[day]],
                "industry_date": vintage,
                "industry": sector or None,
                "industry_rank": rank,
                "ranked": count,
            },
        )
        n += 1
        ranked += rank is not None
    db.commit()
    return {
        "weeks": len(signals),
        "eligible": len(rows),
        "paired": n,
        "ranked": ranked,
        "first": signals[0],
        "last": signals[-1],
    }
