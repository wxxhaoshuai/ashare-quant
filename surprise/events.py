"""Compare intervals to explicitly distinct expectations, with conservative, dated exclusions."""

from collections import Counter, defaultdict
from datetime import date, timedelta

from reconcile import checked
from surprise.brokers import dates, design
from surprise.database import encode, insert, panels, query
from surprise.estimate import estimate, prior_day
from surprise.sources import matched, member
from universe import Universe

DIRECTIONS = {
    "above": "超预期",
    "below": "低于预期",
    "inside": "预期内",
    "mixed": "区间跨界",
    "unknown": "暂不判断",
}
MODES = {
    "analyst": "机构预期",
    "statistical": "模型预期",
    "flash": "首次快报",
    "guidance": "指引兑现",
}


def compare(low, high, expected, expected_high=None):
    """In integer fen. Crossing an edge is not a directional surprise."""
    if expected is None or low is None or high is None or high < low:
        return "unknown", None
    upper = expected if expected_high is None else expected_high
    checked(upper >= expected, "无效预期区间")
    # 10% of the absolute reference, with a 10 million yuan minimum. Losses retain their signs.
    band = max(1_000_000_000, (abs(expected + upper) + 19) // 20)
    if low > upper + band:
        return "above", band
    if high < expected - band:
        return "below", band
    if low >= expected - band and high <= upper + band:
        return "inside", band
    return "mixed", band


def event(
    mode,
    doc,
    cutoff,
    low,
    high,
    expected,
    details,
    reason=None,
    member_day=True,
    bounds=None,
):
    checked(mode in MODES and cutoff < doc["date"], "预期必须在披露日前冻结")
    direction, band = compare(low, high, *(bounds if bounds else (expected,)))
    if reason:
        direction = "unknown"
    return {
        "key": mode + "-" + doc["id"],
        "mode": mode,
        "id": doc["id"],
        "code": doc["code"],
        "name": doc["name"],
        "period": doc["period"],
        "date": doc["date"],
        "cutoff": cutoff,
        "member": int(member_day),
        "expected": expected,
        "low": low,
        "high": high,
        "threshold": band,
        "direction": direction,
        "eligible": int(direction != "unknown"),
        "explanation": reason,
        "details": encode(details),
    }


def early_info(docs, facts):
    """Index only by identity and release date. A *later* correction cannot delete an old event."""
    first = {}
    for x in docs + facts:
        if (
            x["kind"]
            in {"forecast", "flash", "correction", "flash_correction", "actual"}
            and x["period"]
        ):
            key = x["code"], x["period"]
            first[key] = min(first.get(key, x["date"]), x["date"])
    return first


def prior_conflict(doc, first, issuers, edits):
    k = doc["code"], doc["period"]
    if first.get(k, doc["date"]) < doc["date"]:
        return "已有更早的同报告期披露"
    if any(
        r["date"] <= doc["date"]
        and r["id"] != doc["id"]
        and (
            r["period"] == doc["period"]
            or (
                r["period"] is None
                and r["kind"] == "correction"
                and abs(
                    (
                        date.fromisoformat(r["date"])
                        - date.fromisoformat(doc["period"])
                    ).days
                )
                <= 135
            )
        )
        for r in issuers[doc["code"]]
        if r["kind"] != "other"
    ):
        return "同日多份、已有更正或报告期不明"
    if edits.get(doc["id"], "9999-12-31") <= doc["date"]:
        return "存在已生效的新版本"
    return None


def consensus(analysts, cutoff, minimum):
    chosen = [
        x
        for x in analysts
        if x["selected"]
        and x["published"] <= cutoff
        and x["profit"] is not None
        and not x["reason"]
    ]
    checked(
        len({r["firm_id"] for r in chosen})
        == len(chosen)
        == len({r["firm"] for r in chosen}),
        "重复研究机构",
    )
    values = sorted(v["profit"] for v in chosen)
    if len(values) < minimum:
        return None
    n = len(values)
    return (values[(n - 1) // 2] + values[n // 2]) // 2


def broker_events(db, docmap, content, first, issuers, edits, ai, universe):
    plan = design()
    sources = defaultdict(list)
    for r in query(
        db,
        "SELECT * FROM analyst_reports WHERE selected=1 ORDER BY published DESC,report_id DESC",
    ):
        sources[r["event_id"]].append(r)
    groups = panels()
    labels = {
        "research": "复核组",
        "extension": "2025 财年扩展",
        "history": "2021–2024 财年扩展",
    }
    for group, case in ((g, c) for g, cases in groups.items() for c in cases):
        key = case["id"]
        d = docmap[key]
        current = content.get(key, {"state": "待下载", "low": None, "high": None})
        checked(
            all(case[k] == d[k] for k in ("code", "period", "date"))
            and ("sha256" not in case or current["sha"] == case["sha256"]),
            "固定年度样本身份不符",
        )
        start, cutoff = dates(case)
        analysts = sources[key]
        forecast = consensus(analysts, cutoff, plan["broker"]["min_org"])
        n = sum(x["profit"] is not None for x in analysts)
        inferred = ai[key]
        blocked = prior_conflict(d, first, issuers, edits)
        if current["state"] != "双源相符" and not (
            current["state"] == "缺少财务对照" and inferred
        ):
            blocked = "原件金额待核"
        if forecast is None:
            blocked = "不足三家可核实的机构"
        data = {
            "start": start,
            "count": n,
            "selected": len(analysts),
            "cohort": labels[group],
            "group": group,
            "replaced_on": edits.get(key),
            "models": [r["model"] for r in inferred],
            "source_check": current["state"],
            "reports": [r["report_id"] for r in analysts],
        }
        yield event(
            "analyst",
            d,
            cutoff,
            current["low"],
            current["high"],
            forecast,
            data,
            blocked,
            member(universe, d["code"], d["date"]),
        )


def guidance(doc, ref, releases, edits, flashes, universe):
    """The first timely earnings flash/financial statement versus a previously disclosed range."""
    key = doc["code"], doc["period"]
    ordered = sorted(
        releases.get(key, []), key=lambda r: (r["date"], r["kind"] != "flash")
    )
    if not ordered:
        return
    release = ordered[0]
    issued = release["date"]
    if (
        issued <= doc["date"]
        or release["known_day"] != issued
        or edits.get(doc["id"], "9999-12-31") <= issued
        or not doc["period"]
        <= issued
        <= (date.fromisoformat(doc["period"]) + timedelta(days=135)).isoformat()
    ):
        return
    if release["kind"] == "flash" and (*key, issued) not in flashes:
        return
    if not member(universe, doc["code"], issued):
        return
    details = {
        "guide_date": doc["date"],
        "guide_low": ref["low"],
        "guide_high": ref["high"],
        "kind": release["kind"],
        "actual_source": release["source"],
        "actual_offset": release["offset"],
    }
    yield event(
        "guidance",
        {**doc, "date": issued},
        doc["date"],
        release["low"],
        release["high"],
        (ref["low"] + ref["high"]) // 2,
        details,
        bounds=(ref["low"], ref["high"]),
    )


def model_event(mode, d, f, pred, ai, edits):
    id_ = d["id"]
    checked(
        pred["cut"] <= d["date"]
        and pred["last_label"] <= pred["train_cutoff"] < pred["cut"]
        and pred["latest_data"] < pred["cut"],
        "预测时点异常",
    )
    data = {
        k: pred[k]
        for k in (
            "base",
            "base_period",
            "scale",
            "recent_period",
            "train_cutoff",
            "train_n",
            "latest_data",
            "last_label",
        )
    }
    data.update(
        source=f["source"],
        offset=f["offset"],
        models=[r["model"] for r in ai[id_]],
        replaced_on=edits.get(id_),
        baseline_direction=compare(f["low"], f["high"], pred["base"])[0],
    )
    return event(
        mode,
        d,
        prior_day(pred["cut"]),
        f["low"],
        f["high"],
        pred["estimate"],
        data,
    )


def build_events(db, as_of):
    from surprise.consensus import compare_reviews

    validation = compare_reviews()
    checked(not validation.get("conflicts"), "机构抽取未通过原始页码核验")
    docs = query(db, "SELECT * FROM filings WHERE date<=? ORDER BY date,id", (as_of,))
    docmap = {d["id"]: d for d in docs}
    content = {
        r["id"]: r for r in query(db, "SELECT id,state,low,high,sha FROM documents")
    }
    facts = query(
        db, "SELECT * FROM financial WHERE date<=? ORDER BY period,code,kind", (as_of,)
    )
    estimates, model = estimate(db, as_of)
    for item in estimates.values():
        insert(db, "predictions", item)
    first = early_info(docs, facts)
    universe = Universe()
    issuers = defaultdict(list)
    releases = defaultdict(list)
    edits = dict(
        db.execute(
            "SELECT original_id,min(effective_day) FROM revisions GROUP BY original_id"
        )
    )
    ai = defaultdict(list)
    for row in query(db, "SELECT * FROM extractions WHERE accepted=1 ORDER BY model"):
        ai[row["id"]].append(row)
    for d in docs:
        issuers[d["code"]].append(d)
    for f in facts:
        if f["kind"] in ("actual", "flash"):
            releases[f["code"], f["period"]].append(f)
    flashes = {
        (d["code"], d["period"], d["date"])
        for d in docs
        if d["kind"] == "flash" and content.get(d["id"], {}).get("state") == "双源相符"
    }
    for row in broker_events(db, docmap, content, first, issuers, edits, ai, universe):
        insert(db, "events", row)
    coverage = Counter()
    for d, f in matched(docs, facts):
        id_ = d["id"]
        source = content.get(id_, {})
        state = source.get("state", "待下载")
        coverage["matched"] += 1
        if state != "双源相符":
            coverage[state] += 1
            continue
        conflict = prior_conflict(d, first, issuers, edits)
        if conflict:
            coverage["更早披露或版本冲突"] += 1
            continue
        for item in guidance(d, f, releases, edits, flashes, universe):
            insert(db, "events", item)
        pred = estimates.get((d["code"], d["period"]))
        if not pred:
            coverage["缺少模型预期"] += 1
            continue
        record = model_event("statistical", d, f, pred, ai, edits)
        insert(db, "events", record)
        coverage["进入模型对照"] += 1
    # A flash is a point estimate. Do not count it twice when it follows an earlier notice.
    flash_counts = Counter()
    for d in docs:
        if d["kind"] != "flash" or not member(universe, d["code"], d["date"]):
            continue
        flash_counts["all"] += 1
        state = content.get(d["id"], {}).get("state", "待下载")
        if state != "双源相符":
            flash_counts[state] += 1
            continue
        key = (d["code"], d["period"])
        same = [x for x in releases[key] if x["date"] == d["date"]]
        if (
            len(same) != 1
            or same[0]["kind"] != "flash"
            or same[0]["known_day"] != d["date"]
        ):
            flash_counts["数据晚到或同日多份"] += 1
            continue
        if prior_conflict(d, first, issuers, edits):
            flash_counts["此前已有预告或版本冲突"] += 1
            continue
        if key not in estimates:
            flash_counts["缺少模型预期"] += 1
            continue
        insert(
            db, "events", model_event("flash", d, same[0], estimates[key], ai, edits)
        )
        flash_counts["进入快报对照"] += 1
    checked(sum(flash_counts.values()) == flash_counts["all"] * 2, "快报筛选漏斗失衡")
    db.commit()
    checked(sum(coverage.values()) == coverage["matched"] * 2, "筛选漏斗失衡")
    return {
        "coverage": dict(coverage),
        "flash_coverage": dict(flash_counts),
        "model": model,
        "broker_verification": validation,
    }
