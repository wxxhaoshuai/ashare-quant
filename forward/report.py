"""One read-only representation for the live dashboard and its dated offline copy."""

import csv
import io
from pathlib import Path

from forward import BENCH, REPORT
from forward.clock_cn import iso, now
from forward.drill import last_drill
from forward.feed import last_probe
from forward.metrics import describe
from forward.strategy import NAMES
from forward.util import atomic, atomic_chunks, check, digest, encode
from forward.watch import clock_info

HERE = Path(__file__).parent
EXPORTS = ("orders", "fills", "nav", "stocks", "events", "positions", "daily", "market")
OPS = {
    "pause": "暂停撮合",
    "resume": "恢复撮合",
    "restart": "重新观察",
    "install": "封存计划",
    "sample": "行情采样",
    "reconcile": "补核日线",
}
SIDES = {"buy": "买入", "sell": "卖出"}
STATES = {
    "open": "待撮合",
    "partial": "部分成交",
    "expired": "已到期",
    "filled": "已完成",
}
BASE_URL = "http://127.0.0.1:8769/"


def overview(db, *, engine=None, known="", key=""):
    clock = engine.clock() if engine else now()
    meta = clock_info(clock)
    if engine:
        meta["service"] = engine.health()
        meta["fixture"] = not engine.live
    if known and db.head()[1] == known:
        return {"meta": meta}
    for _ in range(2):
        view = db.overview()
        s = view["state"]
        if s["key"] == key:
            break
        plan = db.plan()
        if digest(plan) == s["key"]:
            view["plan"] = plan
            view["probe"] = last_probe(plan)
            view["drill"] = last_drill(s["key"])
            break
    else:
        raise ValueError("计划刚发生变化，请刷新")
    for k in ("previous", "refs", "end_prices", "industries"):
        s.pop(k, None)
    s["confirmed"].pop("prices", None)
    view["measures"] = describe(s)
    s.pop("opening", None)
    view["meta"] = meta
    view["names"] = NAMES
    view["ops"] = OPS
    # All quote delays are relative to capture, not the age of a static file.
    stamps = sorted(q["stamp"] for c, q in s["seen"].items() if c not in s["bad"])
    view["range"] = [stamps[0], stamps[-1]] if stamps else []
    return view


def page(snapshot=None, base=BASE_URL):
    text = (HERE / "dashboard.html").read_text()

    def embedded(v):
        return (
            encode(v)
            .decode("utf8")
            .replace("<", r"\u003c")
            .replace("&", r"\u0026")
            .replace(">", r"\u003e")
        )

    return (
        text.replace("/*THEME*/", (HERE / "style.css").read_text())
        .replace("/*CLIENT*/", (HERE / "app.js").read_text())
        .replace("/*LOCAL_URL*/null", embedded(base))
        .replace("/*PREVIEW*/null", embedded(snapshot))
    )


def _cell(value):
    if isinstance(value, str) and value.lstrip().startswith(
        ("=", "+", "-", "@", "\t", "\r", "\n")
    ):
        return "'" + value
    return value


def _money(fen):
    if fen is not None:
        return f"{'-' if fen < 0 else ''}{abs(fen) // 100}.{abs(fen) % 100:02d}"


def rows(db, table):
    """Amounts in CNY unless a column explicitly says otherwise. Decimal fractions for ratios."""
    check(table in EXPORTS, "未知账页")
    if table == "market":
        info = db.overview()
        s = info["state"]
        p = db.plan()
        check(digest(p) == s["key"], "计划换期，请重新导出")
        yield (
            "计划日",
            "本机最后采样时间",
            "代码",
            "名称",
            "参考收盘元或点",
            "最近有效来源",
            "来源时间",
            "最新价元或点",
            "涨跌小数",
            "买一元",
            "卖一元",
            "可见买股",
            "可见卖股",
            "日内累计成交元",
            "相邻报价秒数",
            "期间新增成交额元",
            "较前次价格变化元",
            "状态",
        )
        for c in s["symbols"]:
            q = s["seen"].get(c, {})
            x = info["deltas"].get(c, {})
            label = "沪深 300" if c == BENCH else p["marks"][c]["name"]
            yield (
                s["session"],
                s["last_sample"],
                c,
                label,
                _money(s["refs"][c]),
                q.get("source"),
                q.get("stamp"),
                _money(q.get("last")),
                q["last"] / q["prev"] - 1 if q else None,
                _money(q.get("bid") or None),
                _money(q.get("ask") or None),
                q.get("bid_size"),
                q.get("ask_size"),
                q.get("amount"),
                x.get("seconds"),
                x.get("amount"),
                _money(x.get("delta")),
                s["bad"].get(c, "已记录" if q else "未采样"),
            )
    elif table == "fills":
        yield (
            "计划编号",
            "账户",
            "本机记录时间",
            "数据源时间",
            "来源",
            "代码",
            "方向",
            "数量股",
            "价格元",
            "成交金额元",
            "总成本元",
            "佣金元",
            "印花税元",
            "过户费元",
            "滑点元",
            "剩余现金元",
            "买一元",
            "卖一元",
            "可见买量股",
            "可见卖量股",
            "增量限制股",
        )
        for f in db.records("fills"):
            yield (
                f["id"],
                NAMES[f["arm"]],
                f["at"],
                f["stamp"],
                f["source"],
                f["code"],
                SIDES[f["side"]],
                f["qty"],
                _money(f["price"]),
                _money(f["gross"]),
                _money(f["cost"]),
                *(
                    _money(f["fees"][k])
                    for k in ("commission", "stamp", "transfer", "impact")
                ),
                _money(f["cash"]),
                _money(f["bid"]),
                _money(f["ask"]),
                f["bid_size"],
                f["ask_size"],
                f["volume_cap"],
            )
    elif table == "nav":
        yield (
            "序号",
            "北京时间",
            "账户",
            "权益元",
            "现金元",
            "累计成本元",
            "已确认最高权益元",
            "最新确认回撤小数",
            "持仓报价齐全",
            "沪深300点",
        )
        for r in db.records("nav"):
            yield (
                r["seq"],
                r["stamp"],
                NAMES[r["arm"]],
                _money(r["equity"]),
                _money(r["cash"]),
                _money(r["fees"]),
                _money(r["peak"]),
                r["drawdown"],
                r["valid"],
                _money(r["ref"]),
            )
    elif table == "daily":
        yield (
            "收盘日",
            "实际记录时间",
            "来源",
            "账户",
            "权益元",
            "当日盈亏元",
            "当日收益小数",
            "现金元",
            "费用元",
            "成交笔数",
            "沪深300点",
        )
        for day in db.state().get("closes", []):
            for k, b in day["books"].items():
                yield (
                    day["day"],
                    day["received"],
                    day["source"],
                    NAMES[k],
                    _money(b["equity"]),
                    _money(b["change"]),
                    b["return"],
                    _money(b["cash"]),
                    _money(b["fees"]),
                    b["fills"],
                    _money(day["index"]),
                )
    elif table == "events":
        yield ("序号", "北京时间", "事件", "记录摘要")
        for r in db.records("events"):
            yield (r["seq"], r["stamp"], OPS[r["kind"]], r["head"])
    else:
        s = db.state()
        p = db.plan()
        check(s["key"] == digest(p), "计划刚换期，请再导出")
        if table == "orders":
            yield (
                "信号日",
                "模拟日",
                "计划编号",
                "账户",
                "代码",
                "名称",
                "行业",
                "方向",
                "参考价元",
                "计划股数",
                "已成交股数",
                "成交金额元",
                "费用元",
                "状态",
                "原因",
            )
            for k in s["policy"]["profiles"]:
                for o in s["books"][k]["orders"]:
                    c = o["code"]
                    yield (
                        s["signal"],
                        s["session"],
                        o["id"],
                        NAMES[k],
                        c,
                        p["marks"][c]["name"],
                        s["industries"][c],
                        SIDES[o["side"]],
                        _money(o["reference"]),
                        o["requested"],
                        o["filled"],
                        _money(o["value"]),
                        _money(o["fees"]),
                        STATES[o["status"]],
                        o["reason"],
                    )
        elif table == "positions":
            yield (
                "截至",
                "账户",
                "代码",
                "名称",
                "数量股",
                "可卖股数",
                "持仓成本元",
                "最近估值元",
                "估值时点",
                "市值元",
                "浮盈元",
                "估值待核",
            )
            for k, b in s["books"].items():
                for c, x in b["positions"].items():
                    market = x["qty"] * x["mark"]
                    yield (
                        s["asof"],
                        NAMES[k],
                        c,
                        p["marks"][c]["name"],
                        x["qty"],
                        x["qty"] - x["locked"],
                        _money(x["cost"]),
                        _money(x["mark"]),
                        x["mark_at"],
                        _money(market),
                        _money(market - x["cost"]),
                        int(c in b["blocked"]),
                    )
        else:
            yield (
                "信号日",
                "代码",
                "名称",
                "行业",
                "收盘元",
                "价量名次",
                "多因子名次",
                "低波名次",
                "价量标签",
                "融资截至",
                "融资买入占成交额小数",
                "融资标签",
                "去差异日标签",
                "余额核对异常",
                "两项持续偏高",
                "本周目标账户",
                "观察清单",
            )
            groups = {
                k: {t["code"] for t in b["targets"]} for k, b in s["books"].items()
            }
            for r in sorted(p["stocks"].values(), key=lambda a: a["combined_rank"]):
                c = r["code"]
                yield (
                    s["signal"],
                    c,
                    r["name"],
                    r["industry"],
                    _money(r["close"]),
                    r["price_rank"],
                    r["combined_rank"],
                    r["defensive_rank"],
                    r["label"],
                    p["credit"]["last"],
                    r.get("buy_share"),
                    r.get("financing"),
                    r.get("sensitivity"),
                    r.get("balance_alert"),
                    r.get("both"),
                    "、".join(
                        NAMES[k] for k in s["policy"]["profiles"] if c in groups[k]
                    ),
                    c in s["symbols"] and c != BENCH,
                )


def csv_chunks(db, table):
    block = io.StringIO(newline="")
    writer = csv.writer(block)
    block.write("\ufeff")
    for row in rows(db, table):
        writer.writerow([_cell(v) for v in row])
        if block.tell() >= 32768:
            yield block.getvalue().encode()
            block.seek(0)
            block.truncate()
    if block.tell():
        yield block.getvalue().encode()


def render(db):
    with db.snapshot() as view:
        info = overview(view)
        check("service" not in info["meta"], "离线报告不得包含控制信息")
        for k in EXPORTS:
            atomic_chunks(REPORT / ("forward_" + k + ".csv"), csv_chunks(view, k))
        atomic(REPORT / "forward.html", page(info))
    print("离线快照", iso(now()), REPORT / "forward.html")
