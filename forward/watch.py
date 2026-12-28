"""Market clock for the foreground application. No operating-system scheduler."""

import threading
import time
from collections import Counter
from datetime import timedelta

from forward import BENCH
from forward.clock_cn import LIVE, PHASE, iso, now, phase, upcoming
from forward.execution import PENDING
from forward.feed import read_live
from forward.journal import LIVE_DB
from forward.util import check


def expired(s, x):
    return iso(x)[:19] >= s["session"] + "T" + s["policy"]["match_until"] and any(
        o["status"] in PENDING for b in s["books"].values() for o in b["orders"]
    )


def due(s, x):
    day = iso(x)[:10]
    if day < s["session"]:
        return False
    segment = phase(x)
    return segment in LIVE or (segment == "after" and s["daily_close"] != day)


def clock_info(dt):
    return {
        "now": iso(dt),
        "phase": phase(dt),
        "phase_label": PHASE[phase(dt)],
        "next": upcoming(dt),
    }


class Engine:
    def __init__(self, db, *, clock=now, fetcher=read_live):
        self.db = db
        self.live = db.path.resolve() == LIVE_DB.resolve()
        check(
            not self.live or (clock is now and fetcher is read_live),
            "正式模拟盘必须使用本机时间和公开行情",
        )
        self.clock = clock
        self.fetcher = fetcher
        self.started = iso(clock())
        self.stop = threading.Event()
        self.guard = threading.Lock()
        self.stats = {
            "started": self.started,
            "beat": None,
            "attempted": None,
            "duration_ms": None,
            "next_poll": None,
            "issue": "",
            "sources": {},
            "fallback": None,
            "rounds": 0,
            "retries": 0,
            "verified": None,
            "stopped": False,
        }
        self.preferred = "tencent"
        self.session = None
        self.backoff = 0

    def _update(self, **values):
        with self.guard:
            self.stats.update(values)

    def health(self):
        with self.guard:
            return dict(self.stats)

    def event_time(self):
        return {} if self.live else {"when": self.clock()}

    def start(self):
        verify = self.db.verify()
        s = self.db.state()
        check(iso(self.clock()) >= s["asof"], "时钟比账本早，停止运行")
        if s["previous"] or expired(s, self.clock()):
            self.db.append("restart", expected=s["key"], **self.event_time())
        self._update(verified=verify, beat=iso(self.clock()))

    def control(self, kind, key):
        check(kind in ("pause", "resume"), "不支持这项控制")
        self.db.append(kind, expected=key, **self.event_time())

    def step(self):
        """Run at most one poll. Re-test time and plan after any blocking network IO."""
        dt = self.clock()
        self._update(beat=iso(dt))
        before = self.db.head()
        s = self.db.state()
        if expired(s, dt):
            s, _ = self.db.append("restart", expected=s["key"], **self.event_time())
            before = self.db.head()
        if self.session != s["key"]:
            self.session = s["key"]
            self.backoff = 0
            self._update(
                issue="", sources={}, next_poll=None, attempted=None, duration_ms=None
            )
        if not due(s, dt):
            self._update(next_poll=None)
            return 2.0
        start = time.monotonic()
        self._update(attempted=iso(dt))
        try:
            quotes, errors = self.fetcher(
                s["symbols"], s["policy"], clock=self.clock, preferred=self.preferred
            )
        except (ValueError, OSError, TimeoutError, RuntimeError) as exc:
            quotes, errors = {}, ["行情读取中断 " + type(exc).__name__]
        if self.stop.is_set():
            return 1.0
        end = self.clock()
        if iso(dt)[:10] != iso(end)[:10] or phase(dt) != phase(end):
            self._update(issue="跨越交易时段，已放弃本轮报价")
            return 1.0
        # Re-read after waiting. Do not warm a buy from an in-flight request
        # started before a pause, restart, reconciliation or weekly plan change.
        if self.db.head() != before:
            self._update(issue="账户已切换，重新观察")
            return 1.0
        state, fills = self.db.tick(
            quotes,
            errors,
            expected=s["key"],
            expected_head=before[1],
            **self.event_time(),
        )
        received = self.clock()
        used = Counter(q.source for c, q in quotes.items() if c not in state["bad"])
        current = quotes.get(BENCH)
        if state["benchmark_ok"] and current:
            self.preferred = current.source
        failed = state["usable"] == 0 or BENCH in state["bad"]
        settle = phase(received) == "after"
        if settle and not state["daily_close"]:
            self.backoff = min(self.backoff + 1, 6)
        elif failed:
            self.backoff = min(self.backoff + 1, 4)
        else:
            self.backoff = 0
        seconds = s["policy"]["poll_seconds"]
        if settle and not state["daily_close"]:
            seconds = min(600, seconds * (2 ** max(0, self.backoff - 1)))
        elif failed:
            seconds = min(60, seconds * (2 ** max(0, self.backoff - 2)))
        spent = time.monotonic() - start
        wait = max(1.0, seconds - spent)
        if self.live and (fills or self.backoff == 1):
            print(
                iso(received),
                f"有效行情 {state['usable']}/{len(s['symbols'])} · 本轮虚拟成交 {len(fills)} 笔",
                flush=True,
            )
        issue = ""
        if failed:
            issue = state["bad"].get(BENCH, "行情暂不可用")
        elif state["holds"]:
            issue = "持仓待核验"
        elif state["bad"]:
            issue = f"{len(state['bad'])} 份报价待更新"
        self._update(
            beat=iso(received),
            next_poll=iso(received + timedelta(seconds=wait))
            if due(state, received)
            else None,
            rounds=self.stats["rounds"] + 1,
            retries=self.backoff,
            duration_ms=round(spent * 1000),
            sources=dict(used),
            issue=issue,
            fallback=("sina" in used),
        )
        return wait

    def run(self):
        while not self.stop.is_set():
            try:
                delay = self.step()
            except Exception as exc:  # noqa: BLE001 -- foreground poll must surface failures and remain pausable
                print(
                    iso(self.clock()),
                    "本轮未写入，等待复查",
                    type(exc).__name__,
                    str(exc)[:160],
                    flush=True,
                )
                self._update(
                    issue="本轮中止，请检查终端 · " + type(exc).__name__, next_poll=None
                )
                delay = 10.0
            deadline = time.monotonic() + delay
            while not self.stop.wait(min(10, max(0, deadline - time.monotonic()))):
                if time.monotonic() >= deadline:
                    break
                self._update(beat=iso(self.clock()))
        self._update(stopped=True)
