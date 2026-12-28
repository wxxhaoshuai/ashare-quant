"""Opening exercise with invented intraday data. Uses only a disposable local journal."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from forward import ARCHIVE, BENCH, REPORT
from forward.clock_cn import iso, now, parse, shift, weekly
from forward.journal import Journal
from forward.quotes import Quote
from forward.util import check, digest, dump, read
from ledger import price_limits


def fake_batch(state, at, volume=200_000, source="tencent", size=500_000):
    day = iso(at)[:10]
    fake = {}
    for code, price in state["refs"].items():
        low, high = (0, 0) if code == BENCH else price_limits(code, day, price, False)
        fake[code] = Quote(
            code=code,
            name="演练",
            stamp=iso(at),
            last=price,
            prev=price,
            bid=price - 1 if high else 0,
            ask=price + 1 if high else 0,
            volume=volume,
            amount=volume * price // 100,
            upper=high,
            lower=low,
            source=source,
            bid_size=size,
            ask_size=size,
            open=price,
            high=price,
            low=price,
            limit_estimated=source == "sina" and bool(high),
        )
    return fake


def _time(day, t):
    return parse(f"{day}T{t}+08:00")


def _run(db, p):
    """Exercise a full opening, outage, pause, settlement and next rebalance."""
    session = p["session"]
    first, _ = db.append("install", p, when=_time(p["signal"], "18:00:00"))

    def tick(
        t,
        n,
        *,
        day=session,
        source="tencent",
        size=500_000,
        drop=False,
        stamp=None,
        empty=False,
    ):
        at = _time(day, t)
        qs = fake_batch(db.state(), _time(day, stamp or t), n, source, size)
        if drop:
            qs.pop(BENCH)
        return db.tick({} if empty else qs, when=at)

    def no_fill(*args, **kw):
        _, fills = tick(*args, **kw)
        check(not fills, "演练出现不应有的成交 " + str(args))

    no_fill("09:29:59", 100_000)
    no_fill("09:30:01", 100_000)
    no_fill("09:30:11", 200_000, drop=True)
    no_fill("09:30:21", 300_000)
    no_fill("09:30:31", 500_000, stamp="09:30:01")
    no_fill("09:30:41", 500_000, stamp="09:30:45")
    no_fill("09:30:51", 0)
    no_fill("09:31:01", 600_000)
    no_fill("09:31:11", 700_000, source="sina")
    _, partial = tick("09:31:21", 800_000, source="sina", size=200)
    orders = {k: len(b["orders"]) for k, b in first["books"].items()}
    count = sum(orders.values())
    if count:
        check(partial and all(f["qty"] <= 200 for f in partial), "未遵守盘口上限")
    no_fill("09:31:22", 800_000, source="sina", stamp="09:31:21")
    db.append("pause", when=_time(session, "09:31:23"))
    no_fill("09:31:31", 900_000)
    db.append("resume", when=_time(session, "09:31:32"))
    no_fill("09:31:41", 1_000_000)
    db = Journal(db.path)
    db.append("restart", when=_time(session, "09:31:42"))
    no_fill("09:31:51", 1_100_000)
    no_fill("09:32:01", 1_200_000, empty=True)
    no_fill("09:32:11", 1_300_000)
    entered, rest = tick("09:32:21", 7_000_000)
    check(
        all(
            pos["locked"] == pos["qty"]
            for b in entered["books"].values()
            for pos in b["positions"].values()
        ),
        "演练买入当日未锁仓",
    )
    check(all(b["cash"] >= 0 for b in entered["books"].values()), "现金为负")
    no_fill("10:00:00", 9_000_000)
    no_fill("11:30:01", 10_000_000)
    no_fill("14:57:00", 12_000_000)
    close, fills = tick("15:00:10", 13_000_000)
    check(not fills and close["daily_close"] == session, "未采到收盘")
    later = session
    while not weekly(later):
        later = shift(later)
        no_fill("09:30:01", 100_000, day=later)
        check(
            not any(
                pos["locked"]
                for b in db.state()["books"].values()
                for pos in b["positions"].values()
            ),
            "次日未解锁",
        )
        no_fill("15:00:10", 13_000_000, day=later)
    # Only this throw-away fixture reverses ranks to exercise the sell leg.
    future = deepcopy(p)
    future.update(signal=later, session=shift(later))
    for row in future["stocks"].values():
        for arm in future["policy"]["profiles"]:
            row[arm] = -row[arm]
    db.append("install", future, when=_time(later, "18:00:00"))
    no_fill("09:30:01", 100_000, day=future["session"])
    _, rotations = tick("09:30:11", 7_000_000, day=future["session"])
    exits = sum(f["side"] == "sell" for f in rotations)
    if count and len(p["stocks"]) > p["policy"]["keep_rank"] * 2:
        check(exits, "演练未覆盖卖出")
    checks = db.verify()
    return {
        "first_orders": orders,
        "watch": len(first["symbols"]),
        "partial_fills": len(partial),
        "first_fills": len(partial) + len(rest),
        "next_sells": exits,
        "next_session": future["session"],
        "checks": checks,
        "session": session,
    }


def exercise(p, save=False):
    with TemporaryDirectory(prefix="paper-exercise-") as tmp:
        root = Path(tmp)
        result = _run(Journal(root / "example.sqlite3", create=True), p)
        late = Journal(root / "late.sqlite3", create=True)
        late.append("install", p, when=_time(p["signal"], "19:00:00"))
        # Late start must not attempt to reconstruct an open or move it to tomorrow.
        s, _ = late.append("restart", when=_time(p["session"], "10:00:00"))
        check(
            all(
                o["status"] == "expired"
                for b in s["books"].values()
                for o in b["orders"]
            ),
            "迟到委托未作废",
        )
        check(late.verify()["fills"] == 0, "错误补单")
    result.update(
        synthetic=True,
        plan=digest(p),
        tested_at=iso(now()),
        passed=True,
        cases=[
            "仅连续竞价",
            "指数缺失",
            "过期与未来时间",
            "零成交",
            "切源重等",
            "盘口部分成交",
            "重复快照",
            "暂停恢复",
            "重启断线",
            "T+1",
            "迟到作废",
            "收盘估值",
            "跨周轮换",
            "逐笔重放",
        ],
    )
    if save:
        dump(ARCHIVE / "drills" / (result["plan"] + ".json"), result)
        dump(REPORT / "forward_drill.json", result)
    return result


def last_drill(key):
    path = ARCHIVE / "drills" / (key + ".json")
    if path.is_file():
        result = read(path)
        check(result["synthetic"] and result["plan"] == key, "演练凭证与计划不同")
        return result
