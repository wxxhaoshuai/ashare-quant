"""One atomic SQLite commit per market poll, with an independent verifiable replay."""

import hashlib
import json
import sqlite3
import zlib
from contextlib import closing, contextmanager, nullcontext
from copy import copy
from dataclasses import asdict
from pathlib import Path

from forward import HOME
from forward.clock_cn import iso, now, parse
from forward.execution import control, install, sample
from forward.metrics import quote_deltas
from forward.quotes import Quote
from forward.reconcile import reconcile
from forward.util import check, digest, encode

LIVE_DB = HOME / "paper.sqlite3"
EMPTY = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
 seq INTEGER PRIMARY KEY, stamp TEXT NOT NULL, kind TEXT NOT NULL, payload BLOB NOT NULL,
 prior TEXT NOT NULL, result TEXT NOT NULL, head TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS current (
 singleton INTEGER PRIMARY KEY CHECK (singleton=1), seq INTEGER NOT NULL REFERENCES events(seq),
 state BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS fills (
 seq INTEGER NOT NULL REFERENCES events(seq), part INTEGER NOT NULL, arm TEXT NOT NULL,
 code TEXT NOT NULL, stamp TEXT NOT NULL, detail TEXT NOT NULL,
 PRIMARY KEY(seq,part), UNIQUE(arm,code,stamp)
);
CREATE TABLE IF NOT EXISTS points (
 seq INTEGER NOT NULL REFERENCES events(seq), arm TEXT NOT NULL, stamp TEXT NOT NULL,
 equity INTEGER NOT NULL, cash INTEGER NOT NULL, fees INTEGER NOT NULL,
 peak INTEGER NOT NULL, drawdown REAL NOT NULL, valid INTEGER NOT NULL, ref INTEGER,
 PRIMARY KEY(seq,arm)
);
CREATE INDEX IF NOT EXISTS points_by_arm ON points(arm,seq);
CREATE INDEX IF NOT EXISTS operations ON events(kind,seq);
"""


def packed(data):
    return zlib.compress(encode(data), 3)


def unpack(data):
    return json.loads(zlib.decompress(data))


def evolve(s, kind, payload, at):
    fills = []
    if kind == "install":
        s = install(s, payload, at)
    else:
        check(s, "尚未封存本周计划")
        if kind == "sample":
            quotes = {c: Quote(**v) for c, v in payload["quotes"].items()}
            fills = sample(s, at, quotes, payload["errors"])
        elif kind == "reconcile":
            reconcile(s, payload, at)
        else:
            control(s, at, kind)
    return s, fills


def points(s, seq, stamp, kind):
    if kind != "sample" or s["last_sample"] != stamp:
        return []
    mark = s["last_index"] or {}
    idx = mark.get("last") if s["benchmark_ok"] else None
    return [
        (
            seq,
            k,
            stamp,
            b["equity"],
            b["cash"],
            b["fees"],
            b["peak"],
            b["dd"],
            int(b["ready"]),
            idx,
        )
        for k, b in sorted(s["books"].items())
    ]


def proof(seq, stamp, kind, blob, prior, result):
    return digest([seq, stamp, kind, hashlib.sha256(blob).hexdigest(), prior, result])


def _read(conn):
    entry = conn.execute(
        "SELECT c.seq,c.state,e.result,e.head FROM current c JOIN events e ON c.seq=e.seq"
    ).fetchone()
    last = conn.execute("SELECT coalesce(max(seq),0) FROM events").fetchone()[0]
    if entry is None:
        check(last == 0, "缺失当前账户，禁止重新初始化")
        return 0, None, EMPTY
    seq, state, result, head = entry
    current = unpack(state)
    check(last == seq and digest(current) == result, "账户快照与流水不一致")
    return seq, current, head


class Journal:
    def __init__(self, path=LIVE_DB, *, create=False):
        self.path = Path(path)
        self._snapshot = None
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(SCHEMA)
        check(self.path.is_file(), "请先准备模拟盘")

    def connection(self, write=False):
        check(not write or self._snapshot is None, "账本快照只读")
        db = sqlite3.connect(
            self.path.resolve().as_uri() + ("?mode=rw" if write else "?mode=ro"),
            uri=True,
            timeout=8,
        )
        db.execute("PRAGMA foreign_keys=ON")
        if write:
            db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        return db

    def reader(self):
        return (
            nullcontext(self._snapshot)
            if self._snapshot is not None
            else closing(self.connection())
        )

    @contextmanager
    def snapshot(self):
        """Keep one read transaction for a report while live sampling continues."""
        with self.reader() as conn:
            view = copy(self)
            view._snapshot = conn
            yield view

    def head(self):
        with self.reader() as db:
            row = db.execute(
                "SELECT seq,head FROM events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            return row if row else (0, EMPTY)

    def state(self):
        with self.reader() as db:
            return _read(db)[1]

    def plan(self):
        with self.reader() as db:
            _, s, _ = _read(db)
            row = db.execute(
                "SELECT payload FROM events WHERE kind='install' ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            check(s and row is not None, "没有已锁定的计划")
            p = unpack(row[0])
            check(s["key"] == digest(p), "计划与账户版本不符")
            return p

    def append(
        self, kind, payload=None, *, when=None, expected=None, expected_head=None
    ):
        """Only a separate test journal accepts a supplied clock."""
        check(
            when is None or self.path.resolve() != LIVE_DB.resolve(),
            "真实模拟账禁止传入测试时间",
        )
        check(
            kind in ("install", "sample", "pause", "resume", "restart", "reconcile"),
            "不支持此操作",
        )
        with closing(self.connection(True)) as db, db:
            seq, s, prior = _read(db)
            dt = when or now()
            stamp = iso(dt)
            if expected_head is not None:
                check(prior == expected_head, "报价返回时账户已改变，重新观察")
            if expected is not None:
                check(s and s["key"] == expected, "行情采集时计划已换期，丢弃该批次")
            if kind == "install" and s and digest(payload) == s["key"]:
                return s, []
            payload = payload or {}
            seq += 1
            # All objects used for replay have exactly the same scalar types.
            blob = packed(payload)
            s, fills = evolve(s, kind, unpack(blob), parse(stamp))
            result = digest(s)
            head = proof(seq, stamp, kind, blob, prior, result)
            db.execute(
                "INSERT INTO events VALUES(?,?,?,?,?,?,?)",
                (seq, stamp, kind, blob, prior, result, head),
            )
            db.executemany(
                "INSERT INTO fills VALUES(?,?,?,?,?,?)",
                [
                    (seq, i, f["arm"], f["code"], f["stamp"], encode(f).decode())
                    for i, f in enumerate(fills)
                ],
            )
            db.executemany(
                "INSERT INTO points VALUES(?,?,?,?,?,?,?,?,?,?)",
                points(s, seq, stamp, kind),
            )
            db.execute(
                "INSERT INTO current VALUES(1,?,?) ON CONFLICT(singleton) DO UPDATE SET seq=excluded.seq,state=excluded.state",
                (seq, packed(s)),
            )
            return s, fills

    def tick(self, quotes, errors=(), **kw):
        return self.append(
            "sample",
            {
                "quotes": {c: asdict(q) for c, q in quotes.items()},
                "errors": list(errors),
            },
            **kw,
        )

    def overview(self):
        """Read a consistent, bounded group of marks for display. Full series are downloadable."""
        with self.reader() as db:
            seq, s, head = _read(db)
            check(s, "尚无持仓计划")
            result = {"seq": seq, "head": head, "state": s, "fills": [], "nav": {}}
            recent = [
                (stamp, unpack(blob))
                for stamp, blob in db.execute(
                    "SELECT stamp,payload FROM events WHERE seq>=? AND kind='sample' ORDER BY seq",
                    (seq - 1,),
                )
            ]
            result["deltas"] = quote_deltas(s, *recent) if len(recent) == 2 else {}
            for arm in s["books"]:
                result["fills"].extend(
                    json.loads(row[0])
                    for row in db.execute(
                        "SELECT detail FROM fills WHERE arm=? ORDER BY seq DESC,part DESC LIMIT 200",
                        (arm,),
                    )
                )
                rows = db.execute(
                    """SELECT stamp,equity,ref,valid FROM points WHERE arm=?
                                ORDER BY seq DESC LIMIT 1600""",
                    (arm,),
                ).fetchall()
                result["nav"][arm] = rows[::-1]
            result["events"] = [
                list(r)
                for r in db.execute(
                    "SELECT seq,stamp,kind FROM events WHERE kind!='sample' ORDER BY seq DESC LIMIT 12"
                )
            ]
            return result

    def records(self, table):
        with self.reader() as db:
            _read(db)
            if table == "fills":
                for (text,) in db.execute("SELECT detail FROM fills ORDER BY seq,part"):
                    yield json.loads(text)
            elif table == "nav":
                cur = db.cursor()
                cur.row_factory = sqlite3.Row
                for r in cur.execute("SELECT * FROM points ORDER BY seq,arm"):
                    yield dict(r)
            elif table == "events":
                cur = db.cursor()
                cur.row_factory = sqlite3.Row
                for r in cur.execute(
                    "SELECT seq,stamp,kind,head FROM events ORDER BY seq"
                ):
                    yield dict(r)
            else:
                raise ValueError("未知账页")

    def verify(self):
        """Recompute every transition, compare each fill and mark, and cross-check cash separately."""
        with self.reader() as db:
            check(
                db.execute("PRAGMA quick_check").fetchone()[0] == "ok",
                "账本存储检查失败",
            )
            check(
                not db.execute("PRAGMA foreign_key_check").fetchall(),
                "账页存在无效引用",
            )
            count, last, final = _read(db)
            check(count > 0, "账本为空")
            cur = None
            prior = EMPTY
            nfill = nmark = nplan = 0
            all_cash = {}
            positions = {}
            daily_buys = {}
            for i, raw in enumerate(db.execute("SELECT * FROM events ORDER BY seq"), 1):
                seq, stamp, kind, blob, previous, result, head = raw
                check(
                    seq == i
                    and prior == previous
                    and head == proof(seq, stamp, kind, blob, prior, result),
                    "流水顺序或输入校验失败",
                )
                payload = unpack(blob)
                if kind == "reconcile" and self.path.resolve() == LIVE_DB.resolve():
                    from forward.close_data import verified_close

                    check(
                        payload
                        == verified_close(
                            payload["day"],
                            list(payload["prices"]),
                            source=payload["source"],
                        ),
                        "补核原始日线不符",
                    )
                cur, fills = evolve(cur, kind, payload, parse(stamp))
                check(digest(cur) == result, "从行情重放后状态不同")
                if kind == "install":
                    nplan += 1
                    for k in cur["books"]:
                        all_cash.setdefault(k, cur["start"])
                ledger = db.execute(
                    "SELECT seq,part,arm,code,stamp,detail FROM fills WHERE seq=? ORDER BY part",
                    (seq,),
                ).fetchall()
                check(len(ledger) == len(fills), "成交笔数不一致")
                for index, f in enumerate(fills):
                    check(
                        ledger[index]
                        == (
                            seq,
                            index,
                            f["arm"],
                            f["code"],
                            f["stamp"],
                            encode(f).decode(),
                        ),
                        "成交明细不一致",
                    )
                    arm, c = f["arm"], f["code"]
                    shares, price = f["qty"], f["price"]
                    gross = price * shares
                    buy = f["side"] == "buy"
                    # Direct integer calculation separate from the project's ledger module.
                    fees = (
                        max(500, (3 * gross + 5000) // 10000)
                        + ((gross + 50000) // 100000)
                        + ((5 * gross + 5000) // 10000) * (1 if buy else 2)
                    )
                    check(fees == f["cost"] and f["gross"] == gross, "费用核对失败")
                    key = (arm, c)
                    daykey = (stamp[:10], arm, c)
                    if buy:
                        daily_buys[daykey] = daily_buys.get(daykey, 0) + shares
                    positions[key] = positions.get(key, 0) + (
                        shares if buy else -shares
                    )
                    check(
                        positions[key] >= daily_buys.get(daykey, 0),
                        "模拟账户出现当日回转",
                    )
                    all_cash[arm] += (-gross if buy else gross) - fees
                    check(all_cash[arm] == f["cash"] >= 0, "逐笔现金不符")
                nfill += len(fills)
                expected = points(cur, seq, stamp, kind)
                actual = db.execute(
                    "SELECT * FROM points WHERE seq=? ORDER BY arm", (seq,)
                ).fetchall()
                check(actual == expected, "逐笔权益不同")
                nmark += len(expected)
                prior = head
            check(prior == final and encode(last) == encode(cur), "重放末状态不符")
            for arm, b in last["books"].items():
                quantities = {c: n for (a, c), n in positions.items() if a == arm and n}
                check(
                    quantities == {c: p["qty"] for c, p in b["positions"].items()}
                    and all_cash[arm] == b["cash"],
                    "剩余持仓或现金不符",
                )
            return {
                "events": count,
                "plans": nplan,
                "fills": nfill,
                "points": nmark,
                "max_error_fen": 0,
                "head": prior,
            }
