"""Read-only diagnostics for the sealed first paper day. All money in integer fen."""

import csv
import io
from collections import Counter, defaultdict
from datetime import timedelta
from itertools import combinations, pairwise
from pathlib import Path

import audit_opening
import day_controls
from alpha.common import encode, guard, write
from alpha.safeguard import INITIAL, KEY, SESSION, SIGNAL, verify_inputs
from check_session_quotes import receipts
from forward.clock_cn import iso, now, parse, shift
from forward.execution import OPEN, check_quote
from forward.journal import LIVE_DB, Journal, unpack
from forward.metrics import describe
from forward.quotes import Quote
from forward.strategy import NAMES
from ledger import charges

ROOT = Path(__file__).resolve().parent
SECTORS = {
    "A": "农林牧渔",
    "B": "采矿",
    "C": "制造",
    "D": "电热气水",
    "E": "建筑",
    "F": "批发零售",
    "G": "运输仓储邮政",
    "H": "住宿餐饮",
    "I": "信息技术与通信",
    "J": "金融",
    "K": "房地产",
    "L": "租赁和商务服务",
    "M": "科研与技术服务",
    "N": "水利环境及公共设施",
    "O": "居民和维修服务",
    "P": "教育",
    "Q": "卫生及社会工作",
    "R": "文体娱乐",
    "S": "综合",
}


def coverage(rows, start, end, clock, step):
    """Count each half-open period once. Pending periods do not count as misses."""
    span = int((end - start).total_seconds())
    guard(step > 0 and span > 0 and span % step == 0, "观察区间与采样步长不兼容")
    passed = max(0, min(span, int((clock - start).total_seconds())))
    marks = [0] * (span // step)
    last = gap = rounds = 0
    valid_times = [0]
    for dt, fresh, complete in rows:
        if not start <= dt < end:
            continue
        t = int((dt - start).total_seconds())
        guard(last <= t <= passed and dt <= clock, "采样时间错位")
        gap, last = max(gap, t - last), t
        # 1 = sampled, 2 = fresh benchmark, 3 = same round plus all books marked
        rank = 1 + int(bool(fresh)) + int(bool(fresh and complete))
        marks[t // step] = max(marks[t // step], rank)
        if rank == 3:
            valid_times.append(t)
        rounds += 1
    valid_times.append(passed)
    left, right = max(pairwise(valid_times), key=lambda pair: pair[1] - pair[0])
    finished = passed // step
    levels = [sum(v >= j for v in marks[:finished]) for j in (1, 2, 3)]
    return {
        "total": len(marks),
        "elapsed": finished,
        "sampled": levels[0],
        "index": levels[1],
        "ready": levels[2],
        "rounds": rounds,
        "seconds": step,
        "tail": passed - last,
        "complete_rounds": len(valid_times) - 2,
        "complete_gap": right - left if passed else None,
        "gap_start": iso(start + timedelta(seconds=left)) if passed else None,
        "gap_end": iso(start + timedelta(seconds=right)) if passed else None,
        "gap": max(gap, passed - last) if passed else None,
        "cells": marks[:finished] + [None] * (len(marks) - finished),
    }


def trading_hours(rows, measured, step):
    """Morning and afternoon are measured independently to omit the lunch break."""
    intervals = []
    for start, end in [("09:30:00", "11:30:00"), ("13:00:00", "14:57:00")]:
        a, b = (parse(SESSION + "T" + t + "+08:00") for t in (start, end))
        part = coverage(rows, a, b, measured, step)
        part.pop("cells")
        intervals.append({"start": start, "end": end, **part})
    return intervals


def open_prices(rows, refs, policy):
    """Only compare against a consistent open repeated at two distinct quote times."""
    obs = defaultdict(lambda: defaultdict(set))
    for stamp, payload in rows:
        at = parse(stamp)
        for code, raw in payload["quotes"].items():
            if code not in refs:
                continue
            q = Quote(**raw)
            if (
                q.code != code
                or check_quote(q, at, policy)
                or q.prev != refs[code]
                or q.open <= 0
                or not q.low <= q.open <= q.high
            ):
                continue
            obs[code][q.open].add(q.stamp)
    return {
        c: price
        for c, variants in obs.items()
        if len(variants) == 1
        for price, times in variants.items()
        if len(times) >= 2
    }


def attribution(orders, fills, opened, closes, costs, start):
    """Separate execution effects from cash, partial fills and the overnight move."""
    paid = sum(f["gross"] for f in fills)
    fee = sum(f["cost"] for f in fills)
    guard(
        paid == sum(o["value"] for o in orders)
        and fee == sum(o["fees"] for o in orders),
        "订单与成交分录不符",
    )
    guard(
        all(o["side"] == "buy" for o in orders)
        and all(f["side"] == "buy" for f in fills),
        "首日仅适用于空仓开始买入",
    )
    ref = sum(o["filled"] * o["reference"] for o in orders)
    single = sum(
        charges(SESSION, o["value"], False, costs).total for o in orders if o["value"]
    )
    result = {
        "paid": paid,
        "fees": fee,
        "split": fee - single,
        "fills": len(fills),
        "vs_last": sum((f["price"] - f["last"]) * f["qty"] for f in fills),
        "vs_ref": paid - ref,
        "overnight": None,
        "movement": None,
        "vs_open": None,
        "missing": sum(o["code"] not in opened for o in orders),
        "bridge": None,
    }
    if any(o["filled"] and o["code"] not in opened for o in orders):
        return result
    open_matched = sum(o["filled"] * opened[o["code"]] for o in orders if o["filled"])
    if fills:
        result.update(
            overnight=open_matched - ref,
            vs_open=paid - open_matched,
            movement=paid - open_matched - result["vs_last"],
        )
    if result["missing"] or not closes or any(o["code"] not in closes for o in orders):
        return result
    ideal = ideal_fees = left_gain = actual = 0
    for o in orders:
        code = o["code"]
        wanted = opened[code] * o["requested"]
        ideal += wanted
        ideal_fees += charges(SESSION, wanted, False, costs).total
        left_gain += (o["requested"] - o["filled"]) * (closes[code] - opened[code])
        actual += o["filled"] * closes[code]
    if ideal + ideal_fees > start:
        result["unfunded"] = True
        return result
    net = actual - paid - fee
    theory = (
        sum(o["requested"] * closes[o["code"]] for o in orders) - ideal - ideal_fees
    )
    gap = theory - net
    guard(gap == paid - open_matched + left_gain + fee - ideal_fees, "收益归因不平")
    result["bridge"] = {
        "sim": net,
        "theoretical": theory,
        "difference": gap,
        "entry": paid - open_matched,
        "unfilled": left_gain,
        "cost_delta": fee - ideal_fees,
    }
    return result


def summarize(values, stocks, equity):
    """Cash is left out of security risk, but included in the denominator."""
    sectors = {}
    for c, v in values.items():
        industry = stocks[c]["industry"]
        guard(industry[:1] in SECTORS and v > 0, "行业代码或金额待核")
        bucket = sectors.setdefault(industry[0], {"value": 0, "items": []})
        bucket["value"] += v
        bucket["items"].append(
            {"code": c, "name": stocks[c]["name"], "value": v, "industry": industry}
        )
    gross = sum(values.values())
    guard(0 <= gross <= equity and equity > 0, "首日现金账户估值异常")
    return {
        "total": equity,
        "invested": gross,
        "count": len(values),
        "sectors": sectors,
    }


def overlap(baskets, stocks):
    out = []
    for k, j in combinations(baskets, 2):
        both = sorted(baskets[k].keys() & baskets[j].keys())
        out.append(
            {
                "a": k,
                "b": j,
                "n": len(both),
                "names": [stocks[c]["name"] for c in both],
                "av": sum(baskets[k][c] for c in both),
                "bv": sum(baskets[j][c] for c in both),
            }
        )
    counts = Counter(c for rows in baskets.values() for c in rows)
    return {
        "pairs": out,
        "unique": len(counts),
        "repeated": sum(n >= 2 for n in counts.values()),
        "all": [stocks[c]["name"] for c in sorted(counts) if counts[c] == len(baskets)],
    }


def day_positions(book, live):
    """Explain first-day locks separately from whether each current mark is available."""
    pos = book["positions"]
    qty = sum(p["qty"] for p in pos.values())
    locked = sum(p["locked"] for p in pos.values())
    guard(
        all(p["qty"] == p["locked"] for p in pos.values())
        and qty == sum(o["filled"] for o in book["orders"]),
        "首日买入与锁定股数不一致",
    )
    result = {
        "shares": qty,
        "locked": locked,
        "sellable": qty - locked,
        "first_possible": shift(SESSION) if qty else None,
        "contributions": None,
    }
    if not live or not qty:
        return result
    items = [i for sector in live["sectors"].values() for i in sector["items"]]
    guard(
        set(pos) == {i["code"] for i in items} and len(pos) == len(items),
        "持仓清单与估值不一致",
    )
    rows = sorted(
        [
            {
                "name": i["name"],
                "code": i["code"],
                "pnl": i["value"] - pos[i["code"]]["cost"],
            }
            for i in items
        ],
        key=lambda row: (-row["pnl"], row["code"]),
    )
    guard(sum(row["pnl"] for row in rows) == live["pnl"], "个股损益与首日净盈亏不同")
    gains = [r for r in rows if r["pnl"] > 0]
    leaders = gains[:3]
    result["contributions"] = {
        "positive": len(gains),
        "negative": sum(r["pnl"] < 0 for r in rows),
        "leaders": leaders,
        "leader_sum": sum(r["pnl"] for r in leaders),
        "other": live["pnl"] - sum(r["pnl"] for r in leaders),
        "rows": rows,
    }
    return result


def entry_times(book, fills, stocks):
    """One row per held security, preserving every received paper fill."""
    groups = defaultdict(list)
    for f in fills:
        guard(
            f["side"] == "buy"
            and f["at"][:10] == SESSION
            and f["qty"] > 0
            and parse(f["stamp"]) <= parse(f["at"]),
            "首日买入时间或数量异常",
        )
        groups[f["code"]].append(f)
    guard(groups.keys() == book["positions"].keys(), "成交与实际持仓代码不符")
    result = []
    orders = {o["code"]: o for o in book["orders"]}
    for c, items in groups.items():
        parts = sorted(items, key=lambda row: row["at"])
        o = orders[c]
        p = book["positions"][c]
        total = sum(f["qty"] for f in parts)
        paid = sum(f["price"] * f["qty"] for f in parts)
        fee = sum(f["cost"] for f in parts)
        guard(
            total == p["qty"] == o["filled"]
            and total <= o["requested"]
            and paid + fee == p["cost"]
            and paid == o["value"]
            and fee == o["fees"]
            and all(f["id"] == o["id"] for f in parts),
            "分笔买入与持仓成本不符",
        )
        result.append(
            {
                "code": c,
                "name": stocks[c]["name"],
                "qty": total,
                "gross": paid,
                "fees": fee,
                "first": parts[0]["at"],
                "last": parts[-1]["at"],
                "full": total == o["requested"],
                "parts": [
                    {x: f[x] for x in ("at", "stamp", "qty", "price", "cost")}
                    for f in parts
                ],
            }
        )
    return sorted(result, key=lambda r: (r["first"], r["last"], r["code"]))


def entry_csv(data):
    buf = io.StringIO(newline="")
    out = csv.writer(buf)
    out.writerow(
        [
            "模拟交易日",
            "账户",
            "代码",
            "名称",
            "首次买入时间",
            "最后买入时间",
            "是否买足",
            "笔数",
            "持有股数",
            "成交均价元（不含费）",
            "成交总金额元",
            "模拟费用元",
            "分笔买入（北京时间 × 股数 @ 元）",
        ]
    )
    for arm in data["order"]:
        for r in data["books"][arm]["entries"]:
            name = r["name"]
            if name.lstrip().startswith(("=", "+", "-", "@")):
                name = "'" + name
            parts = " ｜ ".join(
                f"{f['at'][11:19]} × {f['qty']} @ {f['price'] / 100:.2f}"
                for f in r["parts"]
            )
            out.writerow(
                [
                    data["session"],
                    NAMES[arm],
                    r["code"],
                    name,
                    r["first"][11:19],
                    r["last"][11:19],
                    "是" if r["full"] else "否",
                    len(r["parts"]),
                    r["qty"],
                    f"{r['gross'] / r['qty'] / 100:.4f}",
                    f"{r['gross'] / 100:.2f}",
                    f"{r['fees'] / 100:.2f}",
                    parts,
                ]
            )
    return buf.getvalue().encode("utf-8-sig")


def collect():
    files = verify_inputs()
    with Journal().snapshot() as j, j.reader() as db:
        s, plan = j.state(), j.plan()
        measured = now()
        guard(
            s["key"] == KEY
            and s["policy"]["paper_only"]
            and s["signal"] == SIGNAL
            and s["session"] == SESSION
            and s["day"] in (None, SESSION)
            and db.execute("SELECT head FROM events WHERE seq=1").fetchone()
            == (INITIAL,),
            "本页仅供封存的首次模拟交易日复核，后续日期保留已生成的首日快照",
        )
        cfg = s["policy"]
        audit = j.verify()
        guard(audit["plans"] == 1, "首日计划数量异常")
        start = parse(SESSION + "T" + OPEN + "+08:00")
        end = parse(SESSION + "T" + cfg["match_until"] + "+08:00")
        bounds = (iso(start), iso(end))
        points = db.execute(
            """
            SELECT stamp, min(ref IS NOT NULL), min(valid), count(*)
            FROM points WHERE stamp >= ? AND stamp < ? GROUP BY seq ORDER BY seq
        """,
            (bounds[0], SESSION + "T14:57:00+08:00"),
        ).fetchall()
        guard(all(n == len(NAMES) for _, _, _, n in points), "组合点位残缺")
        observations = [(parse(t), idx, valid) for t, idx, valid, _ in points]
        session_coverage = trading_hours(observations, measured, cfg["poll_seconds"])
        window = coverage(
            observations,
            start,
            end,
            measured,
            cfg["poll_seconds"],
        )
        obs = describe(s)
        guard(
            window["rounds"] == obs["opening"].get("rounds", 0)
            and sum(idx for t, idx, _ in observations if t < end)
            == obs["opening"].get("index_updates", 0),
            "开盘采样计数异常",
        )
        opens = open_prices(
            (
                (t, unpack(buf))
                for t, buf in db.execute(
                    "SELECT stamp,payload FROM events WHERE kind='sample' AND stamp >= ? AND stamp < ? ORDER BY seq",
                    bounds,
                )
            ),
            s["refs"],
            cfg,
        )
        fills = list(j.records("fills"))
        fill_details = (
            audit_opening.inspect(db, s, plan, fills)
            if j.path.resolve() == LIVE_DB.resolve()
            else None
        )
        checks = (
            receipts(db, measured, s, plan, opens)
            if j.path.resolve() == LIVE_DB.resolve()
            else []
        )
        controls = (
            day_controls.read_controls(j, s) if day_controls.SEAL.exists() else None
        )
    closed = s["confirmed"]["day"] == SESSION
    settlement = None
    if closed:
        row = s["closes"][-1]
        guard(
            row["day"] == s["daily_close"] == SESSION
            and row["source"] == s["confirmed"]["source"]
            and parse(SESSION + "T15:00:00+08:00")
            <= parse(row["received"])
            <= measured,
            "日结时间或来源不符",
        )
        settlement = {k: row[k] for k in ("day", "received", "source")}
    closes = s["confirmed"]["prices"] if closed else {}
    stocks = plan["stocks"]
    recent = bool(
        s["last_sample"]
        and s["last_sample"][:10] == SESSION
        and 0
        <= (measured - parse(s["last_sample"])).total_seconds()
        <= cfg["max_quote_gap"]
        and iso(measured)[11:19] < "15:00:00"
    )
    books, plans, held = {}, {}, {}
    for key in cfg["profiles"]:
        b = s["books"][key]
        orders = b["orders"]
        plans[key] = {o["code"]: o["reference"] * o["requested"] for o in orders}
        guard(
            len(plans[key]) == len(orders)
            and all(o["reference"] == stocks[o["code"]]["close"] for o in orders),
            "首日报价基准或订单重复",
        )
        mark_ok = closed or (
            recent
            and b["ready"]
            and not s["holds"]
            and all(
                0
                <= (measured - parse(p["mark_at"])).total_seconds()
                <= cfg["max_quote_age"]
                for p in b["positions"].values()
            )
        )
        key_fills = [f for f in fills if f["arm"] == key]
        a = attribution(orders, key_fills, opens, closes, cfg, s["start"])
        guard(s["start"] - a["paid"] - a["fees"] == b["cash"], "首日现金核对失败")
        live = None
        if mark_ok:
            held[key] = {
                c: p["qty"] * (closes[c] if closed else p["mark"])
                for c, p in b["positions"].items()
            }
            equity = b["cash"] + sum(held[key].values())
            guard(equity == b["equity"], "首日权益核验失败")
            live = summarize(held[key], stocks, equity)
            live.update(
                pnl=equity - s["start"],
                cash=b["cash"],
                locked=sum(
                    p["locked"] * (closes[c] if closed else p["mark"])
                    for c, p in b["positions"].items()
                ),
            )
            if a["bridge"]:
                guard(a["bridge"]["sim"] == live["pnl"], "收盘盈亏与估值不一致")
        pending = [o for o in orders if o["requested"] > o["filled"]]
        books[key] = {
            "name": NAMES[key],
            "plan": summarize(plans[key], stocks, s["start"]),
            "live": live,
            "breached": b["breached"],
            "positions": day_positions(b, live),
            "entries": entry_times(b, key_fills, stocks),
            "max_dd": b["max_dd"] if s["samples"] else None,
            "pending": dict(Counter(o["reason"] for o in pending)),
            "completed": len(orders) - len(pending),
            "partial": sum(o["filled"] > 0 for o in pending),
            "completion": obs["books"][key]["completion"] if window["rounds"] else None,
            "costs": a,
            "pieces": {
                field: sum(f["fees"][field] for f in key_fills)
                for field in ("commission", "stamp", "transfer", "impact")
            },
        }
    sectors = sorted({c for k in books for c in books[k]["plan"]["sectors"]})
    return {
        "generated": iso(measured),
        "asof": s["last_sample"],
        "signal": SIGNAL,
        "session": SESSION,
        "started": measured >= start,
        "done": measured >= end,
        "closed": closed,
        "settlement": settlement,
        "paused": s["paused"],
        "holds": len(s["holds"]),
        "samples": s["samples"],
        "audit": audit,
        "frozen": files,
        "key": s["key"],
        "ready": len(held) == len(books),
        "capital": s["start"],
        "sectors": {x: SECTORS[x] for x in sectors},
        "opening": obs["opening"],
        "window": window,
        "periods": session_coverage,
        "books": books,
        "order": cfg["profiles"],
        "controls": controls,
        "receipts": checks,
        "last_fill": fills[-1]["at"] if fills else None,
        "fill_checks": fill_details,
        "plan_overlap": overlap(plans, stocks),
        "live_overlap": overlap(held, stocks) if len(held) == len(books) else None,
    }


def publish(data, root=ROOT):
    template = (ROOT / "system_review.html").read_text()
    guard(template.count("/*REVIEW_DATA*/") == 1, "模板占位符有误")
    serialized = encode(data).decode().replace("<", "\\u003c")
    write(root / "reports/position_entries.csv", entry_csv(data))
    write(root / "reports/system_review.json", data)
    write(
        root / "reports/system_review.html",
        template.replace("/*REVIEW_DATA*/", serialized),
    )


if __name__ == "__main__":
    data = collect()
    publish(data)
    print(
        data["generated"],
        "收盘已核" if data["closed"] else "收盘待核",
        "事件",
        data["audit"]["events"],
        "模拟成交",
        data["audit"]["fills"],
        "开盘已采时段",
        data["window"]["sampled"],
        "/",
        data["window"]["elapsed"],
    )
    print(ROOT / "reports/system_review.html")
