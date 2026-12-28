"""Build and verify the dated, offline cycle dashboard. All input prices are closes."""

import base64
import csv
import gzip
import io
import json
from datetime import date
from pathlib import Path

from alpha.common import encode, guard, read, sha, write
from forward.clock_cn import now, weekly
from market_cycle import CODES, DATA, FIRST, OUT, ROOT, boards, sectors, source
from market_cycle.model import after_two, scan

STATES = {"waiting": "待确认", "bull": "牛市", "bear": "熊市"}
FOLDER = Path(__file__).parent


def validate_csi300(days, closes, at):
    import pandas as pd

    from adapt import STATES as WEATHER
    from adapt import radar
    from forward import daily, scores

    # Two independent paths check the official price series. One holds the
    # previous research archive, the other the forward provider and its roster.
    archive = pd.read_parquet(ROOT / "data/benchmarks_all.parquet")["000300"]
    old = archive.loc[FIRST : days[-1]]
    values = dict(zip(days, closes, strict=True))
    guard(
        old.index.tolist() == [d for d in days if d <= "2026-12-11"]
        and all(abs(values[d] / 100 - v) < 1e-6 for d, v in old.items()),
        "旧参考行情和本次中证收盘价不一致",
    )
    complete = sorted(
        f.parent.name
        for f in daily.BASE.glob("????-??-??/manifest.json")
        if "2026-12-25" <= f.parent.name <= days[-1] and weekly(f.parent.name)
    )
    guard(bool(complete), "缺少经过验证的周末行情")
    day = complete[-1]
    frame, members, meta = daily.read(day)
    dates, idx, _ = scores._validate(day, frame, members, meta)
    guard(
        dates == [d for d in days if dates[0] <= d <= day]
        and all(int(x) == values[d] for d, x in idx.items()),
        "本地周末行情与中证收盘价不一致",
    )
    week = radar.observed(radar.base(day, at))
    row = scan(days, closes)[days.index(day)]
    guard(
        week["trade"] is False
        and week["weekly"]
        and week["index"] == row["close"]
        and abs(week["observed"]["drop"] + row["dd60"]) < 1e-9,
        "周度判断未能复核",
    )
    return {
        "date": day,
        "state": WEATHER[week["state"]],
        "above": week["above"],
        "eligible": week["eligible"],
        "source": week["source"],
        "dd60": row["dd60"],
        "bench_sessions": len(old),
        "other_sessions": len(dates),
        "first": dates[0],
        "last": dates[-1],
    }


GROUPS = {
    "broad": list(CODES),
    "industry": list(sectors.ROWS),
    "board": list(boards.NAMES),
}
LABELS = {**CODES, **sectors.NAMES, **boards.NAMES}
LEVEL = ["", "一级", "二级", "三级", "四级"]


def common_day(*, clock=now):
    end = source.latest(clock())

    def dates(root):
        return {
            f.parent.name
            for f in root.glob("????-??-??/complete.json")
            if f.parent.name <= end
        }

    overlap = dates(DATA) & dates(boards.ROOT) & dates(sectors.ROOT)
    guard(bool(overlap), "没有同日完整的宽基、行业和市场板块数据")
    return max(overlap)


def enrich(days, series):
    rows = scan(days, series)
    for i, row in enumerate(rows):
        row.update(
            r1=series[i] / series[i - 1] - 1 if i >= 1 else None,
            r60=series[i] / series[i - 60] - 1 if i >= 60 else None,
            high244=max(series[i - 243 : i + 1]) if i >= 243 else None,
            dd244=series[i] / max(series[i - 243 : i + 1]) - 1 if i >= 243 else None,
        )
    return rows


def payload(day, *, clock=now):
    days, series = source.load(day, clock=clock)
    source.check_previous(DATA, days, series, clock=clock)
    aux = validate_csi300(days, series["000300"], clock())
    sector_days, industry = sectors.load(day, clock=clock)
    board_days, exchange = boards.load(day, clock=clock)
    guard(
        days == sector_days == board_days
        and len(LABELS) == len(CODES) + len(sectors.ROWS) + len(boards.NAMES),
        "板块与宽基指数有重复或交易日期不一致",
    )
    series.update(industry)
    series.update(exchange)
    guard(list(series) == list(LABELS), "股票指数列表不一致")
    records = {c: enrich(days, values) for c, values in series.items()}
    for c in LABELS:
        for i in (0, 199, len(days) // 2, len(days) - 2):
            guard(
                enrich(days[: i + 1], series[c][: i + 1]) == records[c][: i + 1],
                "截断未来后历史发生变化 " + c,
            )
    sources = {c: read(DATA / day / f"{c}.info.json") for c in CODES}
    sources.update(
        {c: read(sectors.ROOT / day / f"{c}.info.json") for c in sectors.ROWS}
    )
    sources.update(boards.sources(day, clock=clock))
    return {
        "day": day,
        "first": FIRST,
        "names": LABELS,
        "states": STATES,
        "days": days,
        "records": records,
        "week": aux,
        "sources": sources,
        "industry": sectors.ROWS,
        "scheme": sectors.DOCUMENT["url"],
        "groups": GROUPS,
        "trade": False,
    }


def category(code):
    if code in CODES:
        return "宽基指数"
    if code in boards.NAMES:
        return "市场板块"
    return LEVEL[sectors.ROWS[code]["level"]] + "行业"


def summary(data):
    return {
        "day": data["day"],
        "first": data["first"],
        "count": len(data["days"]),
        "trade": False,
        "week": data["week"],
        "sources": data["sources"],
        "groups": data["groups"],
        "industry": data["industry"],
        "scheme": data["scheme"],
        "indices": {
            code: {
                "name": name,
                "category": category(code),
                **data["records"][code][-1],
            }
            for code, name in data["names"].items()
        },
        "units": "收盘及点位字段为 0.01 点，涨跌幅为小数，日期均按北京时间。",
    }


def table(data, latest=False):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "交易日",
            "指数",
            "收盘点位",
            "已确认周期",
            "周期确认日",
            "本轮起点日",
            "本轮起点",
            "距本轮起点涨跌幅",
            "确认后反向起点日",
            "确认后反向起点",
            "距反向起点涨跌幅",
            "反向确认点位条件",
            "反向确认时间条件",
            "近20日涨跌幅",
            "60日高点日期",
            "60日高点",
            "距60日高点涨跌幅",
            "200日均线",
            "指数代码",
            "类别",
            "指数全称或简称",
            "单日涨跌幅",
            "近60日涨跌幅",
            "距244日高点涨跌幅",
            "近20日涨跌幅减中证全指",
            "来源说明",
        ]
    )
    first = len(data["days"]) - 1 if latest else 0
    names = data.get("names", CODES)
    for i in range(first, len(data["days"])):
        day = data["days"][i]
        base = data["records"]["000985"][i]["r20"]
        for c, name in names.items():
            r = data["records"][c][i]

            def pt(key, r=r):
                if r[key] is None:
                    return ""
                return (
                    f"{r[key] / 100:.5f}" if key == "ma200" else f"{r[key] / 100:.2f}"
                )

            def rate(key, r=r):
                return "" if r.get(key) is None else round(r[key], 10)

            writer.writerow(
                [
                    day,
                    name,
                    pt("close"),
                    STATES[r["state"]],
                    r["confirm"],
                    r["anchor"],
                    pt("base"),
                    rate("move"),
                    r["pivot"],
                    pt("extreme"),
                    rate("reverse"),
                    pt("boundary"),
                    r["mature"],
                    rate("r20"),
                    r["day60"],
                    pt("high60"),
                    rate("dd60"),
                    pt("ma200"),
                    c,
                    category(c),
                    sectors.ROWS.get(c, {}).get("full", name),
                    rate("r1"),
                    rate("r60"),
                    rate("dd244"),
                    round(r["r20"] - base, 10) if base is not None else "",
                    (
                        "发布前回算"
                        if day < sectors.ROWS[c]["launch"]
                        else "指标含发布前历史"
                    )
                    if sectors.ROWS.get(c, {}).get("launch")
                    else "",
                ]
            )
    return buf.getvalue().encode("utf-8-sig")


def for_view(data):
    # Keep prices and identifiers, not a copy of all dates and ratios per row.
    # Every derived field is reconciled with the original CSV in the browser test.
    days = data["days"]
    at = {d: i for i, d in enumerate(days)}

    def pack(r):
        return [
            r["close"],
            {"waiting": 0, "bear": -1, "bull": 1}[r["state"]],
            at.get(r["anchor"]),
            at.get(r["confirm"]),
            at.get(r["pivot"]),
            at.get(r["day60"]),
            round(r["ma200"] * 200) if r["ma200"] else None,
            r["high244"],
        ]

    obj = {k: v for k, v in data.items() if k != "records"}
    obj["maturity"] = [str(after_two(date.fromisoformat(d))) for d in days]
    obj["matrix"] = {
        c: [pack(row) for row in values] for c, values in data["records"].items()
    }
    return obj


def files(data):
    template = (FOLDER / "view.html").read_text(encoding="utf-8")
    for tag, name in (
        ("/*PICKER_JS*/", "picker.js"),
        ("/*SECTOR_STYLE*/", "sectors.css"),
    ):
        guard(template.count(tag) == 1, "页面组件缺失")
        template = template.replace(tag, (FOLDER / name).read_text(encoding="utf-8"))
    guard(template.count("<!--SERIES-->") == 1, "看板模板缺少数据位置")
    txt = json.dumps(
        for_view(data), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    html = template.replace("<!--SERIES-->", txt.replace("<", r"\u003c"))
    downloads = {
        "market_cycle.csv": table(data),
        "market_cycle_snapshot.csv": table(data, latest=True),
        "market_cycle.json": encode(summary(data)) + b"\n",
    }
    guard(html.count("<!--FILES-->") == 1, "下载位置异常")
    packed = encode(
        {
            k: base64.b64encode(gzip.compress(v, compresslevel=4, mtime=0)).decode()
            for k, v in downloads.items()
        }
    ).decode()
    html = html.replace("<!--FILES-->", packed)
    return {**downloads, "market_cycle.html": html.encode()}


def publish(data, check=False):
    bundle = files(data)
    for name, blob in bundle.items():
        if not check:
            write(OUT / name, blob)
        guard((OUT / name).read_bytes() == blob, "展示已变化，请刷新 " + name)
    return {k: sha(OUT / k) for k in bundle}
