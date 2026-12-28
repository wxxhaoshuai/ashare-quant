"""Two-source open/close cross-check for the first local simulation, no order interface."""

import argparse
from collections import Counter
from pathlib import Path

from alpha.common import digest, guard, read, write
from alpha.safeguard import KEY, SESSION, verify_inputs
from forward import BENCH, quotes
from forward.clock_cn import iso, now, parse, phase
from forward.execution import check_quote
from forward.journal import Journal, unpack
from p0.preflight import SOURCES, references

HOME = Path(__file__).resolve().parent / "artifacts/paper_readiness/20261228"


def compare_prices(records, codes, required, expected, at, policy, settled):
    field = "last" if settled else "open"
    stats = Counter()
    output = {}
    for c in codes:
        reason = "ok"
        prices = []
        for source in SOURCES:
            q = records[source].get(c)
            if q is None:
                reason = "missing"
                break
            if q.code != c or q.source != source:
                reason = "invalid"
                break
            if check_quote(q, at, policy, settled):
                reason = "invalid"
                break
            if abs(q.prev - expected[c]) > int(c == BENCH):
                reason = "prior"
                break
            px = getattr(q, field)
            if not px or not q.low <= px <= q.high:
                reason = "range"
                break
            prices.append(px)
        if reason == "ok" and prices[0] != prices[1]:
            reason = "sources"
        if reason == "ok" and c in required and prices[0] != required[c]:
            reason = "ledger"
        stats[reason] += 1
        output[c] = reason
    return {
        "total": len(codes),
        "planned": len(required),
        "verified": sum(output[c] == "ok" for c in required),
        "summary": dict(stats),
        "issues": {c: r for c, r in output.items() if r != "ok"},
    }


def receipts(db, measured, s, plan, opens, folder=HOME):
    """Re-evaluate receipts against this exact journal prefix. Do not merge partial runs."""
    refs = references(plan)
    symbols = sorted(refs)
    orders = {o["code"] for b in s["books"].values() for o in b["orders"]}
    checks = []
    for field in ("open", "close"):
        after = field == "close"
        if after and s["confirmed"]["day"] != SESSION:
            continue
        expected = s["confirmed"]["prices"] if after else opens
        required = {c: expected.get(c) for c in orders}
        if after:
            required[BENCH] = expected[BENCH]
        for file in sorted(folder.glob(field + "??????.json")):
            obj = read(file)
            end = parse(obj.get("received_at", obj["at"]))
            if end > measured:
                continue
            first = parse(obj["start"])
            guard(
                obj["trade"] is False
                and obj["field"] == field
                and iso(end) == obj["at"]
                and iso(first)[:10] == iso(end)[:10] == SESSION
                and first <= end
                and phase(first) == phase(end)
                and phase(end) in ({"after"} if after else {"am", "pm"})
                and db.execute(
                    "select head from events where seq=?", (obj["sequence"],)
                ).fetchone()
                == (obj["head"],),
                "报价核对时间或账本来源异常",
            )
            raw = obj["received"]
            guard(
                digest(raw) == obj["source_hash"]
                and set(raw) == set(SOURCES)
                and all(set(group) <= set(refs) for group in raw.values()),
                "独立报价记录损坏",
            )
            rows = {
                s0: {c: quotes._checked(quotes.Quote(**q)) for c, q in values.items()}
                for s0, values in raw.items()
            }
            audit = compare_prices(
                rows, symbols, required, refs, end, s["policy"], after
            )
            checks.append(
                {
                    "field": field,
                    "at": obj["at"],
                    "verified": audit["verified"],
                    "planned": audit["planned"],
                    "all": audit["total"],
                    "ok": audit["summary"].get("ok", 0),
                    "issues": audit["summary"],
                    "stored_verified": obj["result"]["verified"],
                }
            )
    return checks


def run(after=False):
    from adapt import radar
    from review_system import open_prices

    verify_inputs()
    initial = now()
    guard(
        iso(initial)[:10] == SESSION
        and phase(initial) in ({"after"} if after else {"am", "pm"}),
        "不在首个模拟日的指定核对时段",
    )
    with Journal().snapshot() as j, j.reader() as db:
        st = j.state()
        p = j.plan()
        guard(
            st["key"] == KEY
            and st["policy"]["paper_only"]
            and st["session"] == SESSION,
            "模拟版本或日期变化",
        )
        refs = references(p)
        codes = [BENCH, *sorted(p["marks"])]
        guard(len(codes) == 301 and set(codes) == set(refs), "要求全部公开指数成分")
        if after:
            guard(st["confirmed"]["day"] == SESSION, "请先等待本机日结")
            base = st["confirmed"]["prices"]
        else:
            rows = (
                (t, unpack(data))
                for t, data in db.execute(
                    "SELECT stamp,payload FROM events WHERE kind='sample' AND stamp >= ? AND stamp < ? ORDER BY seq",
                    (SESSION + "T09:30:00+08:00", SESSION + "T10:00:00+08:00"),
                )
            )
            base = open_prices(rows, st["refs"], st["policy"])
        required = {
            o["code"]: base.get(o["code"])
            for b in st["books"].values()
            for o in b["orders"]
        }
        if after:
            required[BENCH] = base[BENCH]
        seq, head = j.head()
    records = {source: {} for source in SOURCES}

    def observe(batch, timeout, provider):
        chunk, errors = quotes.fetch(batch, timeout, provider)
        records[provider].update(chunk)
        return chunk, errors

    if after:
        for source in SOURCES:
            observe(codes, 5.0, source)
    else:
        snapshot = radar.read_once(request=True, get=observe)
        guard(snapshot["trade"] is False, "非只读观察")
        print(snapshot.get("intraday"), snapshot.get("reason", ""))
        write(
            HOME / ("radar" + snapshot["checked"][11:19].replace(":", "") + ".json"),
            snapshot,
            sealed=True,
        )
    received = now()
    guard(
        phase(received) == phase(initial)
        and iso(received)[:10] == SESSION
        and initial <= received,
        "跨时段报价作废",
    )
    outcome = compare_prices(
        records, codes, required, refs, received, st["policy"], after
    )
    record = {
        src: {code: vars(item) for code, item in rows.items()}
        for src, rows in records.items()
    }
    body = {
        "start": iso(initial),
        "at": iso(received),
        "received_at": received.isoformat(),
        "field": "close" if after else "open",
        "result": outcome,
        "source_hash": digest(record),
        "received": record,
        "sequence": seq,
        "head": head,
        "trade": False,
    }
    dest = HOME / (body["field"] + body["at"][11:19].replace(":", "") + ".json")
    write(dest, body, sealed=True)
    print(
        body["field"],
        iso(received),
        outcome["verified"],
        "/",
        outcome["planned"],
        outcome["summary"],
        dest.name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--close", action="store_true")
    run(parser.parse_args().close)
