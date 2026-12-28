"""Read-only guard for the already sealed weekly paper session. No control requests."""

from alpha import HERE, ROOT
from alpha.common import guard, read, sha

SIGNAL = "2026-12-25"
SESSION = "2026-12-28"
INITIAL = "36d7d6f9156d6d40cae9fddd1a242e4575d32ae3717cf9ffd9685afca15beea9"
KEY = "0b9e80567096c06912e28bfd0d874bb850640f243a037a260ef72eb68a29f126"
LOCK = HERE / "paper_inputs.json"
COUNTS = {"price": 19, "combined": 20, "defensive": 20}


def fingerprints():
    targets = [
        p
        for p in (ROOT / "forward").iterdir()
        if p.suffix in (".py", ".json", ".html", ".css", ".js")
    ]
    targets.extend(
        [
            ROOT / "启动模拟盘.command",
            ROOT / f"artifacts/forward/signals/{SIGNAL}.json",
            ROOT / f"data/forward/daily/{SIGNAL}/manifest.json",
            ROOT / f"data/forward/financing/{SIGNAL}/receipt.json",
        ]
    )
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(targets)}


def verify_inputs():
    frozen = read(LOCK)
    guard(
        frozen == fingerprints(), "模拟系统源码、策略或首日已锁资料发生变化，请独立核查"
    )
    plan = read(ROOT / f"artifacts/forward/signals/{SIGNAL}.json")
    guard(
        plan["key"] == KEY
        and plan["plan"]["session"] == SESSION
        and plan["plan"]["policy"]["paper_only"],
        "模拟信号版本变化",
    )
    return len(frozen)


def validate(s, head, first, dt):
    guard(
        first == ("install", INITIAL)
        and s["policy"]["paper_only"]
        and s["first_session"] == SESSION,
        "模拟初始事件或模式有误",
    )
    guard(
        not s["paused"]
        and not s["holds"]
        and all(not b["breached"] and b["ready"] for b in s["books"].values()),
        "模拟暂停、回撤越限或报价待核对",
    )
    before = dt.isoformat(timespec="seconds")[:19] < SESSION + "T09:30:00"
    counts = {k: len(b["orders"]) for k, b in s["books"].items()}
    if before:
        guard(
            s["session"] == SESSION
            and s["signal"] == SIGNAL
            and s["key"] == KEY
            and head == (1, INITIAL),
            "首个开盘窗口前流水发生变化，请只读核查",
        )
        guard(
            counts == COUNTS
            and s["samples"] == 0
            and s["start"] == 100_000_000
            and all(
                b["cash"] == s["start"] and not b["positions"] and not b["fills"]
                for b in s["books"].values()
            ),
            "模拟盘开盘前委托、余额或采样有变化",
        )
    return {
        "session": s["session"],
        "before": before,
        "orders": counts,
        "key": s["key"],
        "events": head[0],
        "paper_only": True,
    }


def check(online=False):
    from forward.clock_cn import now
    from forward.journal import Journal

    n = verify_inputs()
    if online:
        from forward.doctor import assess, read_service

        health = read_service("/api/health")
        page = read_service("/api/status")
    with Journal().snapshot() as journal:
        with journal.reader() as db:
            first = db.execute("SELECT kind,head FROM events WHERE seq=1").fetchone()
        dt = now()
        info = validate(journal.state(), journal.head(), first, dt)
        info.update(time=dt.isoformat(timespec="seconds"), files=n)
        if online:
            info["health"] = assess(journal, health, page, dt)
    return info


def show():
    try:
        result = check(online=True)
    except (OSError, ValueError) as exc:
        raise SystemExit("模拟服务或资料需检查 · " + str(exc)) from None
    h = result["health"]
    print(f"只读核验通过 · {h['time']} · {h['stage']} · 心跳 {h['last']}")
    print(
        f"模拟资料 {result['files']} 份 · 当前信号 {result['key'][:12]} · {h['session']} · 仅虚拟账户"
    )
    print(
        f"{h['profiles']} 组 · 双源核对 {h['matched']} · 委托 {h['orders']} · 采样 {h['probes']} · 模拟成交 {h['fills']}"
    )
    print("交易时段仍需本机唤醒、联网、服务运行和及时有效的报价。")
