"""Commands default to read-only status. Fetching market archives is always explicit."""

import re

from alpha import OUT, REPORT
from alpha.common import guard, read


def _progress():
    from alpha import credit_source as credit
    from alpha import intraday

    statuses = intraday.status()
    dates = credit.parser().sessions(credit.START, credit.STOP)
    count = sum(
        all(
            (credit.RAW / d / p).exists()
            for p in ("sz.xlsx.meta", "sz.meta", "sh_1.meta")
        )
        for d in dates
    )
    print(
        f"五分钟行情区间已缓存 {sum(i['cached'] for i in statuses.values()):,}/{sum(i['target'] for i in statuses.values()):,} · 已发布起点 {min((d for d, m in statuses.items() if m['published']), default='暂无')}"
    )
    print(
        f"融资原件初步齐备 {count}/{len(dates)} 日 · 汇总与日期{'已封存' if credit.STAMP.is_file() else '待完整核对'}"
    )


def status():
    from alpha import design, run, shadow, training

    if not (OUT / "protocol.json").is_file():
        print("方案未封存。")
        return
    protocol = design.lock()
    print(
        f"八期 · {protocol['plan']['id']} · {protocol['locked']} 固定研究口径 · 仅研究"
    )
    if training.RECORD.exists():
        result = read(training.SEARCH)
        print(
            f"训练期 {result['train']['weeks']} 周 · {result['attempts']} 条表达式 · {len(result['selected'])} 条进入验证"
        )
    _progress()
    if run.FINISH.exists():
        run.done()
        run.status(read(run.SUMMARY))
        if (REPORT / "alpha.html").exists():
            print(REPORT / "alpha.html")
    else:
        print("全部历史验证尚未封存。")
    if shadow.DETAIL.is_file():
        print("独立前瞻观察已封存 · 运行 alpha follow 检查到期情况")
    print("周一模拟盘实时检查请运行 .venv/bin/python -s quant.py alpha guard")


def inspect(key):
    from alpha import blend, design, run, shadow, storage, training

    if re.fullmatch(r"(?:(?:sh|sz)\.)?\d{6}", key):
        import pandas as pd

        guard(shadow.DETAIL.is_file(), "尚无完整前瞻观察档案")
        storage.confirm(shadow.HERE, shadow.inputs())
        table = pd.read_parquet(shadow.TABLE)
        selected = table.loc[
            table.code.str.endswith("." + key) if len(key) == 6 else table.code.eq(key)
        ]
        guard(len(selected) == 1, "观察范围内找不到该证券")
        row = selected.iloc[0]
        print(
            f"{row.signal} · {row['name']} {row.code} · {row.industry} · 独立研究排名"
        )
        for arm, title in blend.ARMS.items():
            print(title, int(row["rank_" + arm]))
        print(
            "融资余额核对警报"
            if row["_credit_alert"]
            else "融资余额无逐日警报，仍需检查来源和完整性"
        )
        print("排名不代表持仓或成交，不会送入模拟账户。")
        return
    design.lock()
    result = read(training.SEARCH)
    cat = design.catalog(result)
    key = next((k for k in cat if k.lower() == key.lower()), None)
    guard(key in cat, "未知因子，可查看 reports/alpha_factors.csv")
    x = cat[key]
    print(f"{key} · {x['name']} · {'高值优先' if x['direction'] == 1 else '低值优先'}")
    print(x["formula"])
    if run.FINISH.exists():
        run.done()
        stats = read(run.SUMMARY)["statistics"]
        for row in stats["totals"]:
            if (
                row["epoch"] in blend.SAMPLES
                and row["factor"] == key
                and row["horizon"] == 20
            ):
                ic = f"{row['residual']:.4f}" if row["residual"] is not None else "缺失"
                print(
                    "验证期" if row["epoch"] == "validation" else "近期复核",
                    "控制后相关",
                    ic,
                    "有效周",
                    row["valid"],
                    "/",
                    row["weeks"],
                )
        print("历史门槛通过" if stats["checks"][key]["pass"] else "未通过历史门槛")


def follow(key=None):
    from alpha import blend, design, shadow, training

    guard(shadow.DETAIL.is_file(), "尚无完整前瞻观察档案")
    if key is not None:
        cat = design.catalog(read(training.SEARCH))
        key = next((k for k in cat if k.lower() == key.lower()), None)
        guard(key in cat, "应使用因子标识，可查看 reports/alpha_factors.csv")
        print(f"检查因子 {key} · {cat[key]['name']}")
    labels = {
        "pending": "尚未到期",
        "need_snapshot": "待补齐到期后的已核验日线快照",
        "observed": "已观察",
        "insufficient": "覆盖不足",
    }
    from alpha import extra_watch

    records = shadow.follow()
    single = None
    if key and extra_watch.COMPLETE.is_file():
        single = extra_watch.compare(key, records)
        if single:
            info, _ = single
            if info["active"]:
                print(
                    f"单项观察 · 原价量 80% 加单因子 20% · {info['used']}/{info['rows']} 只使用 · 20 只中与原价量相同 {info['overlap']} 只"
                )
            else:
                print("当周覆盖不足，全部退回原价量，无法核对单项贡献。")
    for r in records:
        print(
            f"{r['horizon']} 交易日 · {r['entry']} 到 {r['end']} · {labels[r['status']]}"
        )
        if r["baskets"]:
            print(f"  依据 {r['snapshot']} 快照 · 端点可用 {r['used']}/{r['eligible']}")
            if key:
                ic = r["rank_ic"][key]
                value = f"{ic:+.4f}" if ic is not None else "样本不足或残差无变化"
                print(
                    f"  {key} 行业与风险控制后秩相关 {value} · 可比 {r['paired'][key]} 只"
                )
            if single and single[0]["active"] and r["horizon"] in single[1]:
                result = single[1][r["horizon"]]
                row = result["single"]
                value = "端点不足" if row["gross"] is None else f"{row['gross']:+.2%}"
                gap = (
                    "端点不足"
                    if result["difference"] is None
                    else f"{100 * result['difference']:+.2f} 个百分点"
                )
                print(
                    f"  单项组合 · {row['used']}/{row['eligible']} · 等权毛收益 {value} · 相对原价量 {gap}"
                )
            for arm, item in r["baskets"].items():
                ret = f"{item['gross']:.2%}" if item["gross"] is not None else "缺失"
                print(
                    f"  {blend.ARMS[arm]} · {item['used']}/{item['eligible']} · 等权毛收益 {ret}"
                )
    print("仅一次截面，须在到期后有完整日线档案才核算。与模拟成交、扣费收益分开记录。")


def command(args):
    action = args.action
    try:
        if action == "status":
            return status()
        if action == "guard":
            from alpha.safeguard import show

            return show()
        if action == "train":
            from alpha.training import run

            return run()
        if action == "benchmark":
            from alpha.benchmark import show

            return show()
        if action == "refit":
            from signals import setup_openmp

            setup_openmp()
            from alpha.refit import show

            return show()
        if action == "inspect":
            return inspect(args.code)
        if action == "follow":
            return follow(args.code)
        from alpha import intraday, run, shadow

        if action == "observe":
            from alpha.report import publish_observation

            detail, stamp = shadow.run()
            publish_observation()
            print(
                stamp["created"],
                detail["date"],
                "· 独立前瞻观察",
                detail["inputs"]["origin"]["eligible"],
                "只 · 不涉及委托",
            )
            return follow()
        if action in ("verify", "audit", "run"):
            from alpha import replay

            repro = action != "run"
            if repro:
                guard(
                    (OUT / "exports.json").is_file(),
                    "缺少导出清单 exports.json，无法完整核验。请先核查归档，再运行 alpha report 重建导出。",
                )
            result = replay.execute(verify=repro, deep=action == "audit")
            run.status(result)
            if action in ("run", "audit"):
                from alpha import ledger_check

                ledger_check.show()
            if shadow.DETAIL.exists() or (
                not repro
                and intraday.status(shadow=True)[shadow.safe.SIGNAL]["published"]
            ):
                shadow.run(verify=repro)
                print("前瞻档案独立核对通过")
        from alpha import report

        if action in ("run", "report"):
            report.render()
            print(REPORT / "alpha.html")
        elif action in ("verify", "audit"):
            guard((OUT / "exports.json").is_file(), "复核期间导出清单缺失")
            report.verify()
            print("报告导出核验通过")
    except (OSError, ValueError, AssertionError) as exc:
        raise SystemExit("八期需检查 · " + str(exc)) from None
