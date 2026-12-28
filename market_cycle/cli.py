"""Manual requests only. Fetching public prices never updates a trading account."""

import json
import subprocess
import sys

from forward.clock_cn import now
from market_cycle import CODES, boards, sectors, source
from market_cycle.report import STATES, common_day, payload, publish, summary


def run(args):
    try:
        end = source.latest(now())
        if args.action == "fetch":
            source.collect(end)
            boards.collect(end)
            sectors.collect(end, progress=not args.json)
        day = common_day()
        if args.action == "fetch" and day != end:
            raise ValueError("归档日期不等于本次收盘日")
        if args.action == "verify":
            sectors.doc_check()
        data = payload(day)
        report = summary(data)
        selected = getattr(args, "code", None)
        if selected:
            selected = selected.strip().upper()
            if selected not in report["indices"]:
                raise ValueError("未知的指数代码")
            report["indices"] = {selected: report["indices"][selected]}
        if args.action in ("fetch", "report", "verify"):
            publish(data, check=args.action == "verify")
        if args.json:
            print(
                json.dumps(
                    {**report, "expected": end, "stale": end != day},
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
        else:
            print(
                "截至",
                day,
                f"收盘 · {len(CODES)} 宽基 · {len(sectors.ROWS)} 行业 · {len(boards.NAMES)} 市场板块 · 只读",
            )
            for code, item in report["indices"].items():
                if (
                    not selected
                    and code not in CODES
                    and sectors.ROWS.get(code, {}).get("level") != 1
                    and code not in boards.NAMES
                ):
                    continue
                stamp = item["confirm"] or "尚待观察"
                change = "—" if item["move"] is None else f"{item['move']:+.2%}"
                print(
                    f"{code} {item['name']} · {item['close'] / 100:,.2f} · {STATES[item['state']]} · {stamp} · 距起点 {change}"
                )
            w = data["week"]
            print(
                f"周度行情 {w['date']} · {w['state']} · 站上 60 日线 {w['above']}/{w['eligible']}"
            )
            if args.action == "verify":
                print("宽基、行业、板块来源、交易日历、截断复算和四个展示文件已复核。")
            if day != end:
                print(f"还缺 {end} 的收盘归档。联网更新请运行 quant.py cycle fetch。")
        return 0
    except (
        ValueError,
        OSError,
        subprocess.SubprocessError,
        KeyError,
        TypeError,
        ArithmeticError,
        RuntimeError,
        AssertionError,
    ) as exc:
        print(
            "牛熊判断暂不可用，请核对中证行情与收盘日期。",
            str(exc)[:190],
            file=sys.stderr,
        )
        return 2
