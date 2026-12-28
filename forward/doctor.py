"""Quick non-mutating check from the CLI, including the already-running local viewer."""

from http.client import HTTPConnection, HTTPException
from json import loads

from forward import BENCH
from forward.clock_cn import LIVE, iso, now, parse, phase
from forward.drill import last_drill
from forward.feed import last_probe
from forward.journal import Journal
from forward.server import HOST, ID, PORT
from forward.util import check, digest


def read_service(route):
    client = HTTPConnection(HOST, PORT, timeout=5)
    try:
        client.request("GET", route)
        res = client.getresponse()
        check(res.status == 200, "本地服务暂时不能展示账户")
        return loads(res.read(8_000_000))
    finally:
        client.close()


def assess(db, health, online, dt):
    s = db.state()
    p = db.plan()
    check(
        health["id"] == ID and health["simulated"] and not health["stopped"],
        "本机模拟进程未运行",
    )
    check(
        health["beat"] and -2 <= (dt - parse(health["beat"])).total_seconds() <= 30,
        "上次服务心跳过早，请核对电脑唤醒和网络",
    )
    check(
        health["phase"] == phase(dt) and online["meta"].get("fixture") is False,
        "不在真实时钟的模拟环境",
    )
    check(
        online["state"]["key"] == s["key"] == digest(p)
        and not online["state"]["paused"],
        "网页计划与账本不同，或撮合已暂停",
    )
    check(
        s["policy"]["paper_only"] and not s["paused"] and not s["holds"],
        "已暂停或有持仓待核实",
    )
    check(
        all(not b["breached"] and b["ready"] for b in s["books"].values()),
        "回撤触线或持仓缺价，暂不能确认可交易",
    )
    t = iso(dt)
    before = t[:19] < s["session"] + "T09:30:00"
    check(phase(dt) != "unknown" and t >= s["asof"], "本机时钟或日历需复查")
    report = last_probe(p)
    drill = last_drill(s["key"])
    if before:
        check(
            drill and drill["passed"] and drill["checks"]["max_error_fen"] == 0,
            "本周隔离开盘演练尚未通过",
        )
        check(report and report["complete"], "最近收盘双源尚未核对完整")
        check(health["next"] == s["session"], "请核对下一次模拟日期")
        if s["session"] == s["first_session"]:
            check(
                not s["samples"]
                and all(
                    b["cash"] == s["start"] and not b["fills"] and not b["positions"]
                    for b in s["books"].values()
                ),
                "开盘前不应存在持仓或采样",
            )
    elif phase(dt) in LIVE:
        q = s["seen"].get(BENCH)
        check(
            q
            and not s["bad"].get(BENCH)
            and s["last_sample"]
            and 0
            <= (dt - parse(q["stamp"])).total_seconds()
            <= s["policy"]["max_quote_age"],
            "尚无有效盘中指数，请检查数据连接",
        )
    window = s["session"] + "T" + s["policy"]["match_until"]
    stage = (
        "等待开盘"
        if before
        else "本轮模拟窗口已过"
        if t[:19] >= window
        else "模拟窗口内"
    )
    return {
        "time": iso(dt),
        "start": health["started"],
        "last": health["beat"],
        "stage": stage,
        "session": s["session"],
        "matched": report["aligned"] if report else 0,
        "watched": len(s["symbols"]),
        "profiles": len(s["books"]),
        "orders": sum(len(b["orders"]) for b in s["books"].values()),
        "fills": sum(b["fills"] for b in s["books"].values()),
        "probes": s["samples"],
    }


def doctor():
    try:
        health = read_service("/api/health")
        online = read_service("/api/status")
        d = assess(Journal(), health, online, now())
    except (OSError, HTTPException, KeyError, ValueError) as exc:
        reason = (
            str(exc)
            if isinstance(exc, ValueError)
            else "无法读取本机模拟服务，请先双击「启动模拟盘.command」"
        )
        raise SystemExit("需检查 · " + reason) from None
    print(f"应用已运行 · {d['stage']} · 本次启动 {d['start']} · 心跳 {d['last']}")
    print(
        f"{d['session']} 09:30–10:00 · {d['profiles']} 组 · 跟踪 {d['watched']} 个标的 · 收盘核对 {d['matched']} 份"
    )
    print(
        f"模拟委托 {d['orders']} 笔 · 累计采样 {d['probes']} 轮 · 累计虚拟成交 {d['fills']} 笔"
    )
    print("本机连接和账本一致。公开报价的时效及可用性取决于实际交易时段。")
