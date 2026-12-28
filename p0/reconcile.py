"""Offline review of the first sealed paper session. No gateway or ledger writes."""

import argparse
import csv
import re
import sqlite3
import sys
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from alpha import safeguard
from alpha.common import guard
from forward.clock_cn import now, parse
from forward.journal import Journal
from forward.strategy import NAMES
from ledger import charges, rounded
from p0.fill_clock import Split, bucket, timestamp

HEADER = "session,arm,fill_id,code,side,status,qty,price_yuan,fee_yuan"
TIMED_HEADER = HEADER + ",trading_datetime"
TOTAL_HEADER = "session,arm,simulation_only,code,side,total_qty"
CODE = re.compile(r"(?:sh\.6|sz\.[03])[0-9]{5}")
SIDES = {"buy": "买入", "sell": "卖出"}
NOTICE = "仅供人工核对，非可导入委托文件。无真实委托，不连接或操作外部模拟盘。"


@dataclass
class Totals:
    qty: int = 0
    gross_fen: int = 0
    fee_fen: int = 0
    fills: int = 0
    cancelled: int = 0
    timing: Split | None = None
    impact_fen: int = 0
    only_qty: bool = False

    @property
    def explicit_fen(self):
        return self.fee_fen - self.impact_fen

    @property
    def average_yuan(self):
        if self.only_qty or not self.qty:
            return "—"
        units = rounded(self.gross_fen * 100, self.qty)
        return f"{units // 10000}.{units % 10000:04d}"


@dataclass(frozen=True)
class Order:
    code: str
    name: str
    side: str
    requested: int
    reference_fen: int
    local: Totals


def _money(fen):
    return f"{fen // 100}.{fen % 100:02d}"


def _orders(state, plan, fills):
    local = defaultdict(Totals)
    policy = state["policy"]
    asof = parse(state["asof"])
    detailed = "slippage_bps" in policy
    for f in fills:
        code, arm, side = f["code"], f["arm"], f["side"]
        guard(
            not detailed or ("at" in f and "fees" in f),
            "本地成交缺少实际撮合时间或费用分项",
        )
        quote = timestamp(f["stamp"], "本地报价")
        at = timestamp(f.get("at", f["stamp"]), "本地撮合")
        guard(
            bucket(quote) == bucket(at) == "window"
            and quote <= at <= asof
            and (at - quote).total_seconds() <= policy.get("max_quote_age", 60)
            and f["id"] == f"{safeguard.SESSION}/{arm}/{code}"
            and all(type(f[k]) is int for k in ("qty", "price", "cost", "gross"))
            and min(f["qty"], f["price"]) > 0
            and f["cost"] >= 0
            and f["gross"] == f["qty"] * f["price"],
            "本地成交日期、标识或金额错误",
        )
        if detailed:
            expected = charges(safeguard.SESSION, f["gross"], side == "sell", policy)
            guard(
                f["fees"] == asdict(expected) and expected.total == f["cost"],
                "按本地规则复算成本不符",
            )
        detail = f.get("fees", {"impact": 0, "other": f["cost"]})
        guard(
            "impact" in detail
            and all(type(n) is int and n >= 0 for n in detail.values())
            and sum(detail.values()) == f["cost"],
            "本地费用分项有误",
        )
        t = local[arm, code, side]
        t.impact_fen += detail["impact"]
        t.qty += f["qty"]
        t.gross_fen += f["gross"]
        t.fee_fen += f["cost"]
        t.fills += 1
    result = {}
    for arm in safeguard.COUNTS:
        book = state["books"][arm]
        rows = []
        seen = set()
        for o in book["orders"]:
            code, side = o["code"], o["side"]
            ref = plan["stocks"][code]
            t = local.pop((arm, code, side), Totals())
            guard(
                CODE.fullmatch(code)
                and code not in seen
                and side in SIDES
                and o["id"] == f"{safeguard.SESSION}/{arm}/{code}"
                and re.fullmatch(r"\w[\w ·-]*", ref["name"])
                and o["reference"] == ref["close"]
                and type(o["requested"]) is int
                and o["requested"] > 0
                and o["requested"] >= o["filled"] == t.qty
                and o["value"] == t.gross_fen
                and o["fees"] == t.fee_fen,
                "本地计划与已记成交不一致或名称不安全",
            )
            seen.add(code)
            rows.append(Order(code, ref["name"], side, o["requested"], ref["close"], t))
        guard(sum(o.local.fills for o in rows) == book["fills"], "本地成交笔数不符")
        result[arm] = rows
    guard(not local, "本地账页存在计划之外的成交")
    return result


def snapshot():
    """Read all three books, the sealed plan and every fill in one transaction."""
    safeguard.verify_inputs()
    with Journal().snapshot() as view:
        with view.reader() as db:
            first = db.execute("SELECT kind,head FROM events WHERE seq=1").fetchone()
        state, head, plan = view.state(), view.head(), view.plan()
        at = now()
        guard(parse(state["asof"]) <= at, "账本最近事件晚于读取时间")
        info = safeguard.validate(state, head, first, at)
        guard(
            info["orders"] == safeguard.COUNTS
            and state["key"] == safeguard.KEY
            and state["session"] == plan["session"] == safeguard.SESSION
            and state["signal"] == plan["signal"] == safeguard.SIGNAL
            and state["policy"] == plan["policy"]
            and plan["policy"]["paper_only"] is True,
            "仅支持首期封存的三个独立模拟方案，账本已换期或不符",
        )
        orders = _orders(state, plan, view.records("fills"))
        opening = state.get("opening") or {}
        window = None
        if opening.get("session") == safeguard.SESSION:
            fields = (
                "first",
                "last",
                "first_fill",
                "rounds",
                "index_updates",
                "liquidity_rounds",
                "paused",
                "longest_gap",
                "valid",
                "symbols",
            )
            window = {k: opening[k] for k in fields}
            guard(
                0 < window["rounds"]
                and window["symbols"] == len(state["symbols"])
                and 0 <= window["valid"] <= window["rounds"] * window["symbols"]
                and all(
                    0 <= window[k] <= window["rounds"]
                    for k in ("index_updates", "liquidity_rounds", "paused")
                ),
                "首期撮合记录统计有误",
            )
        return dict(
            info,
            asof=state["asof"],
            captured=at.isoformat(),
            head=head[1],
            books=orders,
            opening=window,
        )


def _heading(data, arm):
    return [
        f"# {data['session']} · {NAMES[arm]}（{arm}）独立模拟盘",
        "",
        NOTICE,
        f"本地快照 {data['asof']} · 流水 {data['events']} · {data['head'][:12]}",
        "",
    ]


def checklist(data, arm):
    rows = data["books"][arm]
    lines = _heading(data, arm) + [
        (
            f"共 {len(rows)} 条计划。参考价取 {safeguard.SIGNAL} 收盘，固定限价未设。"
            "成交取决于盘中对手报价和模拟规则，三组请分别核对。"
        ),
        "",
        "|代码|名称|方向|计划股数|参考价（元）|固定限价|",
        "|---|---|---|---:|---:|---|",
    ]
    for o in rows:
        lines.append(
            f"|{o.code}|{o.name}|{SIDES[o.side]}|{o.requested}|{_money(o.reference_fen)}|未设|"
        )
    return "\n".join(lines) + "\n"


def _fen(raw, line):
    guard(
        re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,2})?", raw),
        line + "须用非负元金额，最多两位小数",
    )
    whole, _, fraction = raw.partition(".")
    return int(whole) * 100 + int(fraction.ljust(2, "0"))


def _quantities(rows, arm):
    """Exactly one daily figure per code and side. No time, fee or price is inferred."""
    totals = {}
    for row in rows:
        line = f"CSV 第 {rows.line_num} 行 · "
        guard(len(row) == 6, line + "股数简表列数错误")
        day, group, simulated, code, side, n = row
        guard(
            day == safeguard.SESSION and group == arm and simulated == "true",
            line + "仅限同一交易日及方案的模拟股数",
        )
        guard(CODE.fullmatch(code) and side in SIDES, line + "证券代码或方向无效")
        guard((code, side) not in totals, line + "股数简表同一股票和方向只能写一行")
        guard(re.fullmatch(r"[0-9]{1,12}", n), line + "合计股数须为非负整数")
        totals[code, side] = Totals(qty=int(n), only_qty=True)
    guard(totals, "股数简表为空，不能推定零成交")
    return totals


def read_csv(stream, arm, *, cutoff=None):
    """Accept either per-fill increments or a separate, explicit quantity-only file."""
    guard(arm in safeguard.COUNTS, "未知方案")
    rows = csv.reader(stream, strict=True)
    header = next(rows, None)
    if header == TOTAL_HEADER.split(","):
        return _quantities(rows, arm)
    guard(
        header in (HEADER.split(","), TIMED_HEADER.split(",")),
        "请按 template 表头与列序整理模拟成交",
    )
    timed = header == TIMED_HEADER.split(",")
    seen = set()
    totals = defaultdict(Totals)
    for row in rows:
        line = f"CSV 第 {rows.line_num} 行 · "
        guard(len(row) == len(header), line + "列数错误")
        stamp = timestamp(row.pop(), line, cutoff) if timed else None
        date, group, ident, code, side, status, qty, price, fee = row
        guard(date == safeguard.SESSION and group == arm, line + "交易日或方案不符")
        guard(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", ident), line + "记录号无效"
        )
        guard(ident not in seen, line + "重复记录或成交号")
        seen.add(ident)
        guard(CODE.fullmatch(code) and side in SIDES, line + "证券代码或方向无效")
        guard(re.fullmatch(r"[0-9]{1,12}", qty), line + "股数须为非负整数")
        n, p, cost = int(qty), _fen(price, line), _fen(fee, line)
        t = totals[code, side]
        if timed and t.timing is None:
            t.timing = Split()
        if status == "cancelled":
            guard(n == p == cost == 0, line + "撤单行的股数、价格和费用必须全为零")
            t.cancelled += 1
        else:
            guard(
                status == "filled" and n > 0 and p > 0,
                line + "仅接受逐笔正数成交或零值撤单",
            )
            t.qty += n
            if timed:
                t.timing.add(stamp, n)
            t.gross_fen += n * p
            t.fee_fen += cost
            t.fills += 1
    guard(seen, "没有模拟记录，不能凭空表推定零成交")
    return dict(totals)


def compare(data, arm, stream, *, cutoff=None):
    """Return a full outer join of plan, local fills and CSV by code and side."""
    external = read_csv(stream, arm, cutoff=cutoff)
    simple = next(iter(external.values())).only_qty
    planned = {(o.code, o.side): o for o in data["books"][arm]}
    rows = []
    for key in sorted(planned.keys() | external.keys()):
        order = planned.get(key)
        target = order.requested if order else 0
        local = order.local if order else Totals()
        other = external.get(key, Totals(only_qty=simple))
        issues = []
        if not order:
            issues.append(
                "计划外成交"
                if other.qty
                else ("计划外记录" if simple else "计划外撤单")
            )
        elif key not in external:
            issues.append("CSV缺记录")
        elif not other.qty:
            if local.qty:
                issues.append("CSV无成交")
        elif other.qty != target and other.qty != local.qty:
            issues.append("CSV部分成交" if other.qty < target else "CSV超计划")
        if other.timing is not None:
            issues.extend(other.timing.audit(other.qty, local.qty))
        if key in external and local.qty != other.qty:
            issues.append("股数不同")
        if (
            not simple
            and local.qty
            and other.qty
            and local.gross_fen * other.qty != other.gross_fen * local.qty
        ):
            issues.append("均价不同")
        if not simple and key in external and local.explicit_fen != other.fee_fen:
            issues.append("费用不同")
        rows.append(
            {
                "code": key[0],
                "side": key[1],
                "requested": target,
                "local": local,
                "external": other,
                "reported": key in external,
                "issues": issues,
            }
        )
    return rows


def report(data, arm, rows):
    count = sum(bool(r["issues"]) for r in rows)
    if rows and rows[0]["external"].only_qty:
        lines = _heading(data, arm) + [
            f"股数简表，{count} 项需核对。未核查价格、费用、成交时间或笔数。缺记录不视为零。",
            "",
            "|代码|方向|计划股|本地股|外部合计股|提示|",
            "|---|---|---:|---:|---:|---|",
        ]
        for r in rows:
            n = r["local"].qty
            external = r["external"].qty if r["reported"] else "—"
            reason = "、".join(r["issues"]) or (
                "两边相同，均未完成计划" if n < r["requested"] else "数量吻合"
            )
            lines.append(
                f"|{r['code']}|{SIDES[r['side']]}|{r['requested']}|{n}|{external}|{reason}|"
            )
        return "\n".join(lines)
    lines = _heading(data, arm) + [
        (
            f"按证券与方向汇总，{count} 项需核对。金额单位为元。费用对照仅含显性税费，模拟滑点另列。"
            "均价按股数加权，显示四位小数。撤单只计笔数。"
        ),
        "",
        "|代码|方向|计划股|本地股|CSV股|本地均价|CSV均价|本地金额|CSV金额|本地显性税费|CSV显性税费|本地滑点|CSV成交笔|CSV撤单笔|核对结果|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        a, b = r["local"], r["external"]
        if not r["reported"]:
            lines.append(
                f"|{r['code']}|{SIDES[r['side']]}|{r['requested']}|{a.qty}|—|{a.average_yuan}|—|{_money(a.gross_fen)}|—|{_money(a.explicit_fen)}|—|{_money(a.impact_fen)}|—|—|CSV缺记录|"
            )
            continue
        lines.append(
            f"|{r['code']}|{SIDES[r['side']]}|{r['requested']}|{a.qty}|{b.qty}|"
            f"{a.average_yuan}|{b.average_yuan}|{_money(a.gross_fen)}|{_money(b.gross_fen)}|"
            f"{_money(a.explicit_fen)}|{_money(b.fee_fen)}|{_money(a.impact_fen)}|{b.fills}|{b.cancelled}|"
            f"{'、'.join(r['issues']) or ('两边相同，均未完成计划' if a.qty < r['requested'] else '汇总一致')}|"
        )
    timed = [row for row in rows if row["external"].timing is not None]
    if timed:
        lines.extend(
            [
                "",
                "记录中的全部成交均保留。金额和均价按整份文件计算。下表单列本地撮合时段内外的股数。",
                "",
                "|代码|方向|09:30 前|09:30 起至 10:00 前|10:00 起|",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in timed:
            w = row["external"].timing
            lines.append(
                f"|{row['code']}|{SIDES[row['side']]}|{w.early}|{w.window}|{w.late}|"
            )
    else:
        lines.extend(["", "外部记录未提供逐笔时间，不能核实撮合窗口是否一致。"])
    return "\n".join(lines)


def add_arguments(parser):
    parser.description = "首期本地模拟盘只读核对。默认只输出到终端。" + NOTICE
    sub = parser.add_subparsers(dest="review_action", required=True)
    plan = sub.add_parser("plan", help="分方案显示人工核对清单")
    plan.add_argument("--arm", choices=NAMES, help="默认分别显示三组")
    plan.add_argument(
        "--out-dir", type=Path, help="显式新建目录，每组一份 Markdown，拒绝覆盖"
    )
    sub.add_parser("template", help="仅显示自定义 CSV 表头，非官方格式")
    check = sub.add_parser(
        "compare",
        help="对账单个方案的本地模拟成交",
        description=f"仅支持 {safeguard.SESSION} 的自定义 UTF-8 模拟记录。非官方格式。"
        "每行一个唯一记录号（以英文字母或数字开头，可含 ._-），代码用 sh. 或 sz. 加六位数字，"
        "方向 buy/sell。filled 填逐笔新增股数、单价和该笔显性税费（元，最多两位小数，不含另估滑点），"
        "cancelled 三项填 0。只用脱敏模拟数据。退出码 0 汇总一致，1 有差异，2 校验失败。",
    )
    check.add_argument("--arm", required=True, choices=NAMES)
    check.add_argument("--csv", required=True, type=Path, help=HEADER)


def run(args):
    try:
        if args.review_action == "template":
            print(HEADER)
            return 0
        data = snapshot()
        cutoff = parse(data["captured"]) if "captured" in data else now()
        if args.review_action == "compare":
            guard(
                data.get("before") is False, "尚未开盘，不能将预填数据作为实际模拟成交"
            )
            guard(
                args.csv.suffix.lower() == ".csv" and args.csv.is_file(),
                "请选择本地 CSV 文件",
            )
            with args.csv.open(encoding="utf-8-sig", newline="") as stream:
                rows = compare(data, args.arm, stream, cutoff=cutoff)
            print(report(data, args.arm, rows))
            return int(any(r["issues"] for r in rows))
        arms = [args.arm] if args.arm else list(safeguard.COUNTS)
        docs = {k: checklist(data, k) for k in arms}
        if args.out_dir is None:
            print("\n".join(docs.values()), end="")
        else:
            args.out_dir.mkdir(mode=0o700)
            for arm, doc in docs.items():
                path = args.out_dir / f"{safeguard.SESSION}-{arm}.md"
                with path.open("x", encoding="utf-8") as out:
                    out.write(doc)
                print(path)
        return 0
    except (
        OSError,
        ValueError,
        csv.Error,
        sqlite3.Error,
        zlib.error,
        KeyError,
        TypeError,
    ) as exc:
        print(f"无法核对 · {exc}", file=sys.stderr)
        return 2


def main(argv=None):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
