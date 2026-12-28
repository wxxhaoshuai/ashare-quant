"""Offline paper review. No session secrets, outbound requests, orders or account writes."""

import argparse
import csv
import sqlite3
import sys
import zlib
from pathlib import Path

from alpha import safeguard
from alpha.common import encode, guard, write
from forward.clock_cn import iso, now, parse
from forward.strategy import NAMES
from p0 import HERE, REPORTS, reconcile, supermind

LABELS = {"app": "普通模拟炒股", "supermind": "SuperMind 模拟"}
PAGE = REPORTS / "paper_compare.html"
HEADERS = {
    "app": reconcile.HEADER,
    "app_timed": reconcile.TIMED_HEADER,
    "app_total": reconcile.TOTAL_HEADER,
    "supermind": supermind.HEADER,
}


def _super(data, arm, stream, cutoff):
    other = supermind.read_csv(stream, arm, cutoff=cutoff)
    local = {(r.code, r.side): r for r in data["books"][arm]}
    result = []
    for code, side in sorted(set(local) | set(other)):
        key = code, side
        order = local.get(key)
        requested = order.requested if order else 0
        left = order.local if order else reconcile.Totals()
        right = other.get(key, supermind.Totals())
        problems = []
        if not order:
            problems.append("计划外成交")
        elif not right.qty:
            problems.append("缺交割记录")
        elif right.qty != requested and right.qty != left.qty:
            problems.append("部分成交" if right.qty < requested else "超计划")
        problems.extend(right.timing.audit(right.qty, left.qty))
        if left.qty != right.qty:
            problems.append("股数不同")
        result.append(
            {
                "code": code,
                "side": side,
                "requested": requested,
                "local": left,
                "external": right,
                "reported": key in other,
                "issues": problems,
            }
        )
    return result


def _plan(data, arm):
    return [
        {
            "code": order.code,
            "side": order.side,
            "requested": order.requested,
            "local": order.local,
            "external": None,
            "issues": [],
        }
        for order in data["books"][arm]
    ]


def _line(row, plan, source):
    code = row["code"]
    order = plan.get((code, row["side"]))
    qty = row["requested"]
    left = row["local"]
    right = row["external"]
    record = {
        "code": code,
        "name": order.name if order else "不在本组计划",
        "side": reconcile.SIDES[row["side"]],
        "requested": qty,
        "ref": reconcile._money(order.reference_fen) if order else None,
        "local_qty": left.qty,
        "local_fills": left.fills,
        "local_avg": left.average_yuan,
        "local_cost": reconcile._money(left.fee_fen),
        "local_explicit": reconcile._money(left.explicit_fen),
        "local_impact": reconcile._money(left.impact_fen),
        "local_gross": reconcile._money(left.gross_fen),
        "problems": row["issues"],
    }
    if right is not None:
        if not row["reported"] or getattr(right, "only_qty", False):
            record.update(
                qty=right.qty if row["reported"] else None,
                early_qty=None,
                window_qty=None,
                late_qty=None,
                average=None,
                cost=None,
                gross=None,
                fills=None,
                cancelled=None,
            )
            return record
        record.update(
            qty=right.qty,
            gross=reconcile._money(right.gross_fen) if source == "app" else None,
            early_qty=right.timing.early if right.timing is not None else None,
            window_qty=right.timing.window if right.timing is not None else None,
            late_qty=right.timing.late if right.timing is not None else None,
            fills=right.fills,
            average=right.average_yuan,
            cost=(
                right.reported_cost_yuan
                if source == "supermind"
                else reconcile._money(right.fee_fen)
            ),
            cancelled=right.cancelled if source == "app" else None,
        )
    return record


def project(data, *, source=None, arm=None, stream=None, cutoff=None):
    """In a comparison, expose only aggregates for the selected paper portfolio."""
    if source is None:
        guard(stream is None and arm is None, "查看本地计划时不接受外部记录或单个策略")
        groups = list(safeguard.COUNTS)
    else:
        guard(
            source in LABELS and arm in safeguard.COUNTS and stream is not None,
            "请选择数据类型、单一策略及脱敏模拟 CSV",
        )
        guard(
            data.get("before") is False, "本地尚未开盘，不能把预填数据作为实际模拟成交"
        )
        groups = [arm]
    books = {}
    for k in groups:
        orders = data["books"][k]
        guard(len(orders) == safeguard.COUNTS[k], "首期计划笔数不符")
        plan = {(x.code, x.side): x for x in orders}
        guard(len(plan) == len(orders), "首期订单重复")
        if source == "app":
            rows = reconcile.compare(data, k, stream, cutoff=cutoff)
        elif source == "supermind":
            rows = _super(data, k, stream, cutoff)
        else:
            rows = _plan(data, k)
        times = [
            x["external"].timing
            for x in rows
            if x["external"] is not None and x["external"].timing is not None
        ]
        books[k] = {
            "only_qty": any(getattr(x["external"], "only_qty", False) for x in rows),
            "times": {
                name: sum(getattr(z, name) for z in times)
                for name in ("early", "window", "late")
            }
            if times
            else None,
            "name": NAMES[k],
            "orders": len(orders),
            "planned": sum(x.requested for x in orders),
            "fills": sum(x.local.fills for x in orders),
            "quantity": sum(x.local.qty for x in orders),
            "cost": reconcile._money(sum(x.local.fee_fen for x in orders)),
            "problem_count": sum(1 for x in rows if x["issues"]),
            "local_incomplete": sum(int(o.local.qty < o.requested) for o in orders),
            "rows": [_line(row, plan, source) for row in rows],
        }
    return {
        "session": safeguard.SESSION,
        "asof": data["asof"],
        "head": data["head"][:12],
        "events": data["events"],
        "before": data.get("before"),
        "opening": data.get("opening"),
        "groups": groups,
        "books": books,
        "mode": source,
        "label": LABELS.get(source, "本地模拟盘"),
        "templates": HEADERS if not source else None,
    }


def page(model):
    text = (HERE / "desk.html").read_text(encoding="utf-8")
    payload = (
        encode(model)
        .decode()
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    guard(text.count("/*PAYLOAD*/") == 1, "核对页模板不符")
    script = (
        "" if model["mode"] else (HERE / "paper_form.js").read_text(encoding="utf-8")
    )
    guard(
        text.count("/*FORM*/") == 1 and "</script" not in script.lower(),
        "整理表模板不符",
    )
    return text.replace("/*FORM*/", script).replace("/*PAYLOAD*/", payload).encode()


def templates():
    for tag, header in HEADERS.items():
        yield f"paper_{tag}_template.csv", (header + "\n").encode("utf-8-sig")


def build(source=None, arm=None, filename=None, out=None):
    if source is None:
        guard(not (filename or arm or out), "本地快照仅限默认输出")
    else:
        guard(
            source in LABELS
            and filename
            and arm
            and out
            and filename.suffix.lower() == ".csv"
            and out.suffix.lower() == ".html"
            and filename.is_file()
            and 0 < filename.stat().st_size <= 4 * 1024 * 1024
            and not out.exists()
            and not out.is_symlink()
            and out.parent.is_dir(),
            "对账需选择来源、方案、至多 4 MiB 的 CSV 和新 HTML 路径，不能覆盖",
        )
    data = reconcile.snapshot()
    cutoff = parse(data["captured"]) if "captured" in data else now()
    if source:
        with filename.open(encoding="utf-8-sig", newline="") as f:
            payload = project(data, source=source, arm=arm, stream=f, cutoff=cutoff)
    else:
        payload = project(data)
    payload["captured"] = iso(cutoff)
    rendered = page(payload)
    if source is None:
        for name, header in templates():
            target = REPORTS / name
            # Never replace a template which someone may already have filled in.
            if not target.exists() and not target.is_symlink():
                write(target, header, sealed=True)
        write(PAGE, rendered)
        path = PAGE
    else:
        path = out
        # Write into a user-selected *new* path, never replace the current baseline.
        write(path, rendered, sealed=True)
    guard(path.read_bytes() == rendered, "核对页校验失败")
    return path, payload


def add_arguments(cmd):
    cmd.description = (
        "查看本地模拟快照。对账仅处理首期单一方案的自定义脱敏 CSV，不上传或提交委托。"
    )
    cmd.add_argument(
        "--source", choices=LABELS, help="普通模拟的整理表或 SuperMind 的整理表"
    )
    cmd.add_argument("--arm", choices=NAMES, help="与外部模拟对应的本地方案")
    cmd.add_argument("--csv", type=Path, help="仅含模拟成交信息的 UTF-8 整理表")
    cmd.add_argument("--out", type=Path, help="指定新的对账 HTML 文件，拒绝覆盖")


def run(args):
    try:
        path, d = build(args.source, args.arm, args.csv, args.out)
    except (
        OSError,
        csv.Error,
        KeyError,
        ValueError,
        TypeError,
        sqlite3.Error,
        zlib.error,
    ) as exc:
        print("无法生成模拟对照 ·", str(exc)[:280], file=sys.stderr)
        return 2
    print("本机只读快照 ·", d["captured"], "· 仅虚拟账户 · 未向外部发送任何信息")
    for key in d["groups"]:
        b = d["books"][key]
        print(
            b["name"],
            f"计划 {b['orders']} 笔 · 本地成交 {b['fills']} 笔",
            (f"· {b['problem_count']} 项需复核" if d["mode"] else "· 未导入外部记录"),
        )
    print(path)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
