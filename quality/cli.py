"""CLI for the frozen study, with no API calls or connection to a broker."""


def register(commands):
    from pathlib import Path

    parser = commands.add_parser(
        "quality", help="五期公告经营证据、AI 选股和两年目标对照"
    )
    subs = parser.add_subparsers(dest="action", required=True)
    for key, label in (
        ("build", "从冻结答卷回放模拟账户并生成网页"),
        ("verify", "重新复算并验证账本、事件及网页"),
        ("report", "仅用已核验结果生成看板"),
        ("packets", "导出已登记的历史阅读材料"),
        ("status", "查看历史研究结果"),
    ):
        subs.add_parser(key, help=label)
    detail = subs.add_parser("inspect", help="按证券代码或公告编号查入选依据")
    detail.add_argument("code", help="六位证券代码或十位公告编号")
    detail.add_argument("--scope", choices=("analyst", "statistical"))
    intake = subs.add_parser(
        "forward", help="核对已封存名单，生成未读公开材料或登记答卷"
    )
    intake.add_argument("--answer", type=Path, help="当前批次的 UTF-8 纯文本答卷")


def inspect(data, identifier, scope):
    from quality import SCOPES

    found = 0
    for key, g in data["groups"].items():
        if scope and key != scope:
            continue
        for x in sorted(g["events"], key=lambda r: r["date"], reverse=True):
            if identifier not in (x["code"], x["id"]):
                continue
            found += 1
            w = x["windows"]["20"]
            impact = w["reason"] or f"{w['excess']:+.2%}"
            print(
                f"{SCOPES[key]} · {x['date']} · {x['name']} {x['id']} · {x['strength']} · 组 {x['arms']}"
            )
            print(f"{x['view']}。待核实　{x['question']}？")
            print(
                f"20 日超额 {impact} · {x['file']} · 引用页码",
                *[q["page"] for q in x["cited"]],
            )
            for note in ("audit", "evidence_note", "mask_note"):
                if x[note]:
                    print("复核　" + x[note])
    if not found:
        raise ValueError("指定范围内找不到该公告或公司")


def command(args):
    from quality import REPORTS
    from quality.build import read, replay, status
    from quality.packets import prepare
    from quality.report import render

    try:
        if args.action == "forward":
            from quality.inbox import run

            return run(args.answer)
        if args.action == "packets":
            prepare()
            return
        verify = args.action == "verify"
        data = replay(verify) if args.action in ("build", "verify") else read()
        if args.action == "inspect":
            return inspect(data, args.code, args.scope)
        if args.action != "status":
            render(data, verify)
            print("复算与归档一致" if verify else "已生成", REPORTS / "quality.html")
        status(data)
    except (ValueError, OSError, KeyError) as e:
        raise SystemExit(f"公告质量研究已停止　{e}") from e
