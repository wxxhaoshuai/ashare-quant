"""CSI300 research and a local, quote-only paper account. Never submits a broker order."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "artifacts"


def execute(*args):
    result = subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


def status():
    print(f"本地研究环境 · Python {sys.version.split()[0]} · {ROOT}")
    errors = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if "==" not in line:
            continue
        name, expected = line.split("==")
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = "未安装"
        if actual != expected:
            errors.append(f"{name} 预期 {expected}，实际 {actual}")
    print("依赖版本一致" if not errors else "\n".join(errors))
    for phase, title in [("dev", "开发期"), ("holdout", "保留期")]:
        jobs = DATA / f"{phase}_bars.json"
        if not jobs.exists():
            continue
        plan = json.loads(jobs.read_bytes())
        n = sum((DATA / "raw" / "bars" / f"{c}_{a}_{b}.json").exists() for c, a, b in plan)
        print(f"{title}日线已缓存 {n}/{len(plan)} 个区间")
    for item in [
        "universe.json",
        "benchmarks_checks.json",
        "dev/manifest.json",
        "dev/features.json",
        "dev/scores.json",
    ]:
        path = DATA / item
        print(("就绪" if path.is_file() else "未生成"), item)
    out = OUT
    if (out / "dev-latest.json").exists():
        loc = json.loads((out / "dev-latest.json").read_bytes())
        path = ROOT / loc["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != loc["sha256"]:
            raise SystemExit("研究结果已改动，请重新核对")
        result = json.loads(path.read_bytes())
        print("开发期入选", result["candidate"] or "无")
    if (out / "reserved-completed.json").is_file() and not errors:
        from evaluation import latest
        from integrity import submission
        from report import TITLES, describe_failures

        record = submission()
        r = json.loads(latest(True).read_bytes())
        n = record["locked"]
        a = r["results"][n]["standard"]["reserved"]
        print(
            f"保留期 {a['first']} 至 {a['last']} · {TITLES[n]} · {describe_failures(record['failures'][n])}"
        )
        print(
            f"净收益 {a['total']:.2%} · 全收益基准 {a['benchmark_total']:.2%} · 最大回撤 {a['drawdown']:.2%}"
        )
        print("前瞻候选", record["eligible"] or "无", "· 未接券商")
        print("交互看板", ROOT / "reports" / "index.html")
        if (OUT / "growth" / "completed.json").is_file():
            execute("grow.py", "status")
            print("两年目标看板", ROOT / "reports" / "growth.html")
            if (OUT / "regime/completed.json").is_file():
                execute("quant.py", "regime", "status")
            if (OUT / "rotation/completed.json").is_file():
                execute("quant.py", "rotation", "status")
            if (ROOT / "reports/notices.json").is_file():
                execute("quant.py", "notices", "status")
    elif (out / "reserved-started.json").is_file():
        print("保留期已提交，结果尚未核验")
    else:
        print("保留期未使用")
    if (OUT / "surprise/snapshot.json").is_file():
        execute("quant.py", "surprise", "status")
    if (OUT / "quality/completed.json").is_file():
        execute("quant.py", "quality", "status")
    if (OUT / "flow/exports.json").is_file():
        execute("quant.py", "flow", "status")
    if (DATA / "forward/paper.sqlite3").is_file():
        execute("quant.py", "forward", "status")
    if (OUT / "alpha/protocol.json").is_file():
        execute("quant.py", "alpha", "status")
    if (OUT / "p0/v2.1/r2/complete.json").is_file():
        execute("quant.py", "p0", "status")
    if (OUT / "p0lab/r3/evaluation/complete.json").is_file():
        execute("quant.py", "p0lab", "status")
    if errors:
        raise SystemExit(1)


def main():
    from surprise.cli import register

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register(commands)
    from quality.cli import register as register_quality

    register_quality(commands)
    from forward.cli import register as register_forward

    register_forward(commands)
    cycle = commands.add_parser("cycle", help="宽基、行业和市场板块的牛熊判断与周度对照")
    cycle.add_argument("action", nargs="?", default="status", choices=["status", "report", "fetch", "verify"])
    cycle.add_argument("--code", help="只显示选定指数，例如 399986 或 H30182")
    cycle.add_argument("--json", action="store_true", help="按指数返回收盘状态")
    radar = commands.add_parser("radar", help="单次只读行情判断，盘中可选两源估算")
    radar.add_argument("--quotes", action="store_true", help="仅在连续竞价时请求完整公开成分与基准")
    radar.add_argument("--json", action="store_true", help="输出结构化记录")
    adaptive = commands.add_parser("adapt", help="行情适应性 · 选股、仓位、归因和周末观察")
    if sys.argv[1:2] == ["adapt"]:
        from adapt.cli import register as register_adapt

        register_adapt(adaptive)
    lab = commands.add_parser("p0lab", help="八期第三轮 · 选股、成本和前瞻观察对照")
    if sys.argv[1:2] == ["p0lab"]:
        from p0lab.cli import register as register_lab

        register_lab(lab)
    p0 = commands.add_parser("p0", help="八期资金与量价、稳定性、模拟盘复查及对账")
    if sys.argv[1:2] == ["p0"]:
        from p0.cli import register as register_p0

        register_p0(p0)
    alpha = commands.add_parser("alpha", help="八期因子挖掘、独立验证和前瞻观察")
    alpha.add_argument("action", nargs="?", default="status", choices=[
        "status", "train", "benchmark", "refit", "run", "verify", "audit", "report",
        "inspect", "guard", "observe", "follow",
    ])
    alpha.add_argument("code", nargs="?", help="inspect 使用六位证券代码或因子标识，follow 可指定因子标识")
    flow = commands.add_parser("flow", help="六期量价、融资行为与 AI 多因子研究")
    flow.add_argument("action", choices=["run", "verify", "replay", "report", "status", "inspect", "compute", "history", "audit-history"])
    flow.add_argument("code", nargs="?", help="inspect 使用六位证券代码")
    commands.add_parser("status", help="检查本地环境和缓存")
    commands.add_parser("test", help="运行自动化测试")
    commands.add_parser("example", help="核算 2021 年端午节调仓周")
    research = commands.add_parser("research", help="只用本地缓存重建开发期回测和报告")
    research.add_argument("--retrain", action="store_true", help="在隔离目录从头训练开发期模型")
    commands.add_parser("verify", help="从磁盘复算所有账户及截断数据后的模型")
    commands.add_parser("report", help="从已验证账本导出离线报告")
    growth = commands.add_parser("growth", help="二期两年翻倍目标，开发期多起点模拟和复核")
    growth.add_argument(
        "action", nargs="?", default="run",
        choices=["run", "verify", "replay", "report", "status"],
        help="使用本地数据运行、逐笔核验、隔离重训、更新报告或查看结论",
    )
    rotation = commands.add_parser("rotation", help="四期行业排名、轮动回测与仓位核验")
    rotation.add_argument("action", choices=["run", "verify", "replay", "report", "status",
                                             "inspect", "bounds", "minutes"])
    rotation.add_argument("--date", help="inspect 时按周收盘日查看排名")
    notices = commands.add_parser("notices", help="本地 5090 公告阅读、证据核对与离线验证")
    notices.add_argument("action", choices=["status", "report", "verify", "fetch", "infer", "select", "add"])
    notices.add_argument("--deploy", action="store_true", help="将缺少的推理程序按摘要部署到 gpu5090")
    notices.add_argument("--url", help="add 使用的巨潮资讯公开 PDF 直链")
    regime = commands.add_parser("regime", help="三期市场环境识别、独立观察与模拟控仓对照")
    regime.add_argument(
        "action", nargs="?", default="run",
        choices=["run", "verify", "replay", "report", "status", "inspect", "observe"],
    )
    regime.add_argument("--date", help="inspect 时查指定周信号，如 2020-06-05，默认最近完整周快照")
    regime.add_argument("--fetch", action="store_true", help="observe 时手动读取当日公开行情并保存独立快照")
    breadth = commands.add_parser("breadth", help="市场广度、收盘快照和 ETF 加仓对照")
    breadth.add_argument("action", choices=["run", "verify", "fetch"], nargs="?", default="run")
    qx = commands.add_parser("quxian", help="曲线超哥 ETF 日线代理，开发期两年目标验证")
    qx.add_argument("action", choices=["run", "verify"], nargs="?", default="run")
    commands.add_parser("etf", help="重做宽基 ETF 对照，仅使用开发期本地缓存")
    commands.add_parser("crosscheck", help="核对 ETF 定期报告和历史股票收盘价")
    observation = commands.add_parser(
        "observe", help="检查调样和六条日线的最近一次收盘后采样，不产生交易信号"
    )
    observation.add_argument(
        "--fetch", action="store_true", help="只读采集今天的独立样本，不能回填历史时间"
    )
    fields = commands.add_parser("observe-values", help="复核当日全成分估值和换手快照，和历史回测隔离")
    fields.add_argument("--fetch",action="store_true",help="需要当日名单已核实，只采截至当前的收盘数据")
    paper = commands.add_parser("paper", help="按冻结信号回放一个历史调仓周")
    paper.add_argument("--signal", default="2021-06-11")
    paper.add_argument("--strategy", default="defensive")
    paper.add_argument("--through")
    args = parser.parse_args()
    if args.command == "cycle":
        from market_cycle.cli import run as cycle_run

        raise SystemExit(cycle_run(args))
    if args.command == "radar":
        from adapt.radar import command as market_reading

        raise SystemExit(market_reading(args))
    if args.command == "adapt":
        from adapt.cli import safe

        raise SystemExit(safe(args))
    if args.command == "p0lab":
        from p0lab.cli import safe

        raise SystemExit(safe(args))
    if args.command == "p0":
        from p0.cli import safe

        raise SystemExit(safe(args))
    if args.command == "alpha":
        if args.action == "inspect" and not args.code:
            parser.error("alpha inspect 需要证券代码或因子标识")
        if args.code and args.action not in ("inspect", "follow"):
            parser.error("只有 alpha inspect 和 alpha follow 接受标识")
        from alpha.cli import command

        return command(args)
    if args.command == "forward":
        from forward.cli import command

        return command(args)
    if args.command == "breadth":
        from breadth.cli import command

        command(args.action)
        if args.action != "verify":
            execute("report.py", "--dashboard")
        return
    if args.command == "flow":
        if (args.action == "inspect") != bool(args.code):
            parser.error("仅 flow inspect 需要股票代码")
        from flow.run import command

        return command(args)
    if args.command == "quality":
        from quality.cli import command

        command(args)
        if args.action in ("build", "report"):
            if (OUT / "surprise/snapshot.json").is_file():
                execute("quant.py", "surprise", "report")
            elif (OUT / "reserved-completed.json").is_file():
                execute("report.py", "--dashboard")
        return
    if args.command == "surprise":
        from surprise.cli import command

        command(args)
        if args.action in ("build", "report") and (OUT / "reserved-completed.json").is_file():
            execute("report.py", "--dashboard")
        return
    if args.command == "status":
        return status()
    if args.command == "rotation":
        if args.date and args.action != "inspect":
            parser.error("--date 仅适用于 rotation inspect")
        if args.action in ("run", "verify", "replay", "bounds", "minutes"):
            from signals import setup_openmp

            setup_openmp()
        from rotation.cli import command

        return command(args.action, args.date)
    if args.command == "notices":
        if (args.action == "add") != bool(args.url):
            parser.error("仅 notices add 需要 --url")
        if args.deploy and args.action not in ("add", "infer", "select"):
            parser.error("--deploy 只用于显式推理")
        from disclosures.cli import command

        return command(args.action, args.url, args.deploy)
    if args.command == "regime":
        if args.date and args.action != "inspect":
            parser.error("--date 仅适用于 regime inspect")
        if args.fetch and args.action != "observe":
            parser.error("--fetch 仅适用于 regime observe")
        if args.action == "observe":
            from regime.forward import observe

            observe(args.fetch)
            if args.fetch and (OUT / "regime/completed.json").is_file():
                execute("quant.py", "regime", "report")
                if (OUT / "rotation/completed.json").is_file():
                    execute("quant.py", "rotation", "report")
            return
        if args.action in ("run", "replay"):
            from signals import setup_openmp

            setup_openmp()
        from regime.cli import command

        command(args.action, args.date)
        return
    if args.command == "quxian":
        execute("quxian.py", args.action)
        if args.action == "run":
            execute("report.py", "--dashboard")
        return
    if args.command == "growth":
        execute("grow.py", args.action)
        if args.action in ("run", "replay", "report"):
            execute("report.py", "--dashboard")
        return
    if args.command == "test":
        execute("-m", "unittest", "discover", "-v")
    if args.command == "example":
        execute("walkthrough.py")
    if args.command == "etf":
        execute("etf.py")
    if args.command == "crosscheck":
        execute("fund_checks.py")
        if (ROOT / "reports/growth_prices.json").exists():
            execute("-m", "growth.annual")
    if args.command == "observe":
        execute("freshness.py", *(["--fetch"] if args.fetch else []))
    if args.command == "observe-values":
        execute("-m","growth.tape", *(["--fetch"] if args.fetch else []))
    if args.command == "research" and (OUT / "frozen.json").is_file():
        execute("reproduce.py", *([] if args.retrain else ["--cached"]))
    elif args.command == "research":
        for command in [
            ("universe.py",),
            ("benchmarks.py",),
            ("assemble.py",),
            ("walkthrough.py",),
            ("features.py",),
            ("validate.py", "--features-only"),
            ("signals.py",),
            ("evaluation.py",),
        ]:
            execute(*command)
    if args.command in ("research", "verify"):
        execute("validate.py")
        if args.command == "verify" and (OUT / "growth" / "completed.json").is_file():
            execute("grow.py", "verify")
            execute("-m", "growth.annual")
        if args.command == "verify" and (OUT / "quxian" / "summary.json").is_file():
            execute("quxian.py", "verify")
        if args.command == "verify" and (OUT / "breadth/exports.json").is_file():
            execute("quant.py", "breadth", "verify")
        if args.command == "verify" and (OUT / "regime/completed.json").is_file():
            execute("quant.py", "regime", "verify")
        if args.command == "verify" and (OUT / "rotation/completed.json").is_file():
            execute("quant.py", "rotation", "verify")
        if args.command == "verify" and (OUT / "disclosures/inference.json").is_file():
            execute("quant.py", "notices", "verify")
        if args.command == "verify" and (OUT / "surprise/snapshot.json").is_file():
            execute("quant.py", "surprise", "verify")
        if args.command == "verify" and (OUT / "quality/completed.json").is_file():
            execute("quant.py", "quality", "verify")
        if args.command == "verify" and (OUT / "flow/exports.json").is_file():
            execute("factor_review.py", "--verify")
            execute("quant.py", "flow", "verify")
        if args.command == "verify" and (DATA / "forward/paper.sqlite3").is_file():
            execute("quant.py", "forward", "verify")
        if args.command == "verify" and (OUT / "alpha/r1/complete.json").is_file():
            execute("quant.py", "alpha", "verify")
        if args.command == "verify" and (OUT / "p0/v2.1/r2/complete.json").is_file():
            execute("quant.py", "p0", "verify")
        if args.command == "verify" and (OUT / "p0lab/r3/evaluation/complete.json").is_file():
            execute("quant.py", "p0lab", "verify")
        if (OUT / "reserved-completed.json").is_file():
            execute("integrity.py")
            execute("fund_checks.py")
            execute("etf.py")
            if (ROOT / "reports/freshness.json").exists():
                execute("freshness.py")
            if (ROOT / "reports/growth_observations.json").exists():
                execute("-m","growth.tape")
        else:
            execute("evaluation.py", "--audit")
        execute("-m", "unittest", "discover", "-q")
        execute(
            "paper.py", "--signal", "2021-06-11", "--through", "2021-06-18", "--strategy", "defensive"
        )
    if args.command in ("research", "report"):
        if args.command == "report" and (OUT / "reserved-completed.json").is_file():
            execute("integrity.py")
        if (OUT / "growth" / "completed.json").is_file():
            execute("grow.py", "report")
        if (OUT / "regime/completed.json").is_file():
            execute("quant.py", "regime", "report")
        if (OUT / "rotation/completed.json").is_file():
            execute("quant.py", "rotation", "report")
        if (OUT / "disclosures/inference.json").is_file():
            execute("quant.py", "notices", "report")
        if (OUT / "quality/completed.json").is_file():
            from quality.build import read as read_quality
            from quality.report import render as render_quality

            render_quality(read_quality())
        if (OUT / "surprise/snapshot.json").is_file():
            from surprise.build import checked_record
            from surprise.report import render

            render(checked_record())
        if (OUT / "flow/exports.json").is_file():
            execute("quant.py", "flow", "report")
        if (OUT / "alpha/r1/complete.json").is_file():
            execute("quant.py", "alpha", "report")
        if (OUT / "p0/v2.1/r2/complete.json").is_file():
            execute("quant.py", "p0", "report")
        if (OUT / "p0lab/r3/evaluation/complete.json").is_file():
            execute("quant.py", "p0lab", "report")
        execute("report.py", "--dashboard")
    if args.command == "paper":
        execute(
            "paper.py",
            "--signal",
            args.signal,
            "--strategy",
            args.strategy,
            *(["--through", args.through] if args.through else []),
        )


if __name__ == "__main__":
    # Keep unrelated personal Python packages out of the project and all child processes.
    os.environ["PYTHONNOUSERSITE"] = "1"
    if not sys.flags.no_user_site:
        os.execv(sys.executable, [sys.executable, "-s", str(Path(__file__).resolve()), *sys.argv[1:]])
    main()
