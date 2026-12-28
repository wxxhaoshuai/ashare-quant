"""Foreground trading-day lab. Only the public quote reader needs a network in the background."""


def register(commands):
    parser = commands.add_parser("forward", help="七期 · 本机模拟盘与开盘核验")
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare", help="仅在周末收盘至下一开盘前封存新模拟计划")
    prep.add_argument(
        "--fetch", action="store_true", help="允许只读更新公开行情、成分和融资数据"
    )
    prep.add_argument(
        "--without-credit",
        action="store_true",
        help="缺融资原件时显式禁用本周融资观察，不影响模型",
    )
    close = sub.add_parser("close", help="按顺序核对已错过的收盘记录，不改变历史成交")
    close.add_argument(
        "--fetch", action="store_true", help="仅下载缺少的交易日收盘证据"
    )
    start = sub.add_parser("serve", help="开启本机前台看板，盘中读取报价并模拟")
    start.add_argument("--open", action="store_true", help="同时打开浏览器")
    for name, help_text in [
        ("doctor", "只读核对正在运行的本机服务、开盘计划与账本"),
        ("status", "查看本地账户和报价状态"),
        ("verify", "离线复算真实模拟流水及每版选股"),
        ("probe", "开盘前只读核对上周收盘的两个公开来源"),
        ("report", "生成离线快照和 CSV"),
        ("drill", "临时账本模拟开盘，绝不修改实测数据"),
    ]:
        sub.add_parser(name, help=help_text)


def status(db):
    from forward.clock_cn import PHASE, iso, now, phase
    from forward.feed import last_probe
    from forward.strategy import NAMES

    t = now()
    s = db.state()
    print(
        "仅本地模拟",
        iso(t),
        PHASE[phase(t)],
        "已暂停" if s["paused"] else "允许在窗口内模拟",
    )
    print(
        f"信号 {s['signal']} · {s['session']} 09:30–10:00 · {len(s['symbols']) - 1} 只股票与沪深 300"
    )
    print(
        f"封存时间 {s['prepared_at']} · 采样 {s['samples']} 轮 · 最后接收 {s['last_sample'] or '等待开市'}"
    )
    for k in s["policy"]["profiles"]:
        b = s["books"][k]
        print(
            f"{NAMES[k]} · 权益 {b['equity'] / 100:,.2f} 元 · 现金 {b['cash'] / 100:,.2f} · 模拟委托 {len(b['orders'])} · 累计成交 {b['fills']} · 持仓 {len(b['positions'])} · 最大回撤 {b['max_dd']:.2%}",
            "待核" if not b["ready"] else "",
        )
    report = last_probe(db.plan())
    if report:
        print(
            f"{report['day']} 收盘核对 {report['aligned']}/{report['requested']}，不是盘中可用性测试"
        )
    if s["holds"]:
        print("等待核实", s["holds"])
    print("计划摘要", s["key"], "· 账本版本", db.head()[0])


def exercise(db):
    from forward.drill import exercise as drill
    from forward.util import check

    before = db.head()
    result = drill(db.plan(), save=True)
    after = db.head()
    if before != after:
        # Another running application may be polling. Exercising does not use its path.
        print("实测服务在演练期间另有记录，请用 verify 单独核实。")
    check(result["synthetic"] and result["passed"], "开盘演练未通过")
    print(
        f"隔离演练成功 · {len(result['cases'])} 类检查 · 合成成交 {result['checks']['fills']} 笔 · 逐笔误差 {result['checks']['max_error_fen']} 分 · 实测账本版本 {before[0]} → {after[0]}"
    )
    return result


def prepare(args):
    from forward.clock_cn import iso, now, shift
    from forward.feed import probe
    from forward.journal import LIVE_DB, Journal
    from forward.prepare import latest_week, snapshot
    from forward.reconcile import recover
    from forward.util import check

    x = now()
    day = latest_week(x)
    session = shift(day)
    active = Journal() if LIVE_DB.exists() else None
    if active and active.state() and active.state()["signal"] == day:
        print("本轮已封存，沿用现有计划。不会重置账户或重复委托。")
        return active
    check(
        iso(x)[:19] < session + "T09:30:00",
        "本周计划已过准备期，请等待本周最后交易日 16:00 后",
    )
    p = snapshot(day, fetch=args.fetch, with_credit=not args.without_credit)
    if active and active.state():
        active.verify()
        recover(active, fetch=args.fetch)
    db = Journal(create=True)
    db.append("install", p)
    if args.fetch and (iso(now())[:10] < session or now().hour < 9):
        probe(p)
    exercise(db)
    return db


def verify(db):
    from contextlib import closing

    from forward import daily
    from forward.drill import exercise as drill
    from forward.drill import last_drill
    from forward.feed import last_probe
    from forward.journal import unpack
    from forward.prepare import path_for, reproduce
    from forward.util import check, read

    result = db.verify()
    print(
        f"账本逐笔复核通过 · {result['events']} 条记录 · {result['fills']} 笔成交 · {result['points']} 个估值点 · 误差 {result['max_error_fen']} 分"
    )
    with closing(db.connection()) as connection:
        plans = [
            unpack(row[0])
            for row in connection.execute(
                "SELECT payload FROM events WHERE kind='install' AND seq<=? ORDER BY seq",
                (result["events"],),
            )
        ]
    for p in plans:
        day = p["signal"]
        daily.verify(day)
        key = reproduce(p)
        check(read(path_for(day)) == {"plan": p, "key": key}, "计划归档不匹配")
        report = last_probe(p)
        if report:
            print(f"双源快照已重算 {report['aligned']}/{report['requested']}")
        print(day, "日线、成分、融资状态和评分一致", key[:12])
    previous = last_drill(key)
    if previous:
        again = drill(plans[-1])
        check(
            {k: v for k, v in again.items() if k != "tested_at"}
            == {k: v for k, v in previous.items() if k != "tested_at"},
            "隔离演练重放不一致",
        )
        print("隔离开盘演练重放一致")


def command(args):
    from forward.journal import Journal
    from forward.report import render

    if args.action == "doctor":
        from forward.doctor import doctor

        return doctor()
    if args.action == "serve":
        from forward.server import serve

        return serve(args.open)
    db = prepare(args) if args.action == "prepare" else Journal()
    if args.action == "status":
        return status(db)
    if args.action == "verify":
        return verify(db)
    if args.action == "drill":
        exercise(db)
    if args.action == "probe":
        from forward.feed import probe

        probe(db.plan())
    if args.action == "close":
        from forward.reconcile import recover

        db.verify()
        print("已核验日线", recover(db, fetch=args.fetch) or "没有需补核的收盘")
    render(db)
    status(db)
