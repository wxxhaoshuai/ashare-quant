"""Published CSI All Share industry series, independent of the four broad indices."""

import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from alpha.common import guard, read, sha, write
from forward.clock_cn import iso, local, now, parse
from market_cycle import DATA, FIRST, source

CATALOGUE = Path(__file__).with_name("industries.json")
PLAN = DATA / "industry-method-20260817.pdf"
ROOT = DATA / "sectors"
VERSION = "0044154d479aaaa0c903a148f4f28c04ff10cf05c427898fac2e9802df8adcab"
DOCUMENT = read(CATALOGUE)
ROWS = {x["code"]: dict(x) for x in DOCUMENT["indices"]}
# Preserve the original appendix separately, then apply the CSI fact sheet.
ROWS["H30187"].update(
    name="化工",
    short="全指化工",
    full="中证全指化工指数",
    former="化学制品",
    note="https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/H30187factsheet.pdf",
)
ROWS["932588"].update(
    launch="2026-08-17",
    note="https://finance.sina.com.cn/wm/2026-08-14/doc-ininhnxq2616414.shtml",
)
FULL = {k: r["full"] for k, r in ROWS.items()}
NAMES = {k: r["name"] for k, r in ROWS.items()}
SHORT = {k: r["short"] for k, r in ROWS.items()}


def catalogue():
    guard(sha(PLAN) == DOCUMENT["sha256"] == VERSION, "中证行业编制方案版本不一致")
    guard(
        len(ROWS) == len(DOCUMENT["indices"]) == 77
        and Counter(r["level"] for r in ROWS.values()) == {1: 11, 2: 31, 3: 30, 4: 5}
        and all(re.fullmatch(r"(?:H[0-9]{5}|[0-9]{6})", c) for c in ROWS),
        "行业目录不完整",
    )
    return ROWS


def doc_check():
    import pdfplumber

    actual = []
    current = None
    with pdfplumber.open(PLAN) as book:
        for pg, page in enumerate(book.pages[2:], 3):
            for tb in page.extract_tables():
                for parts in tb:
                    name, short, c = [
                        item.replace("\n", "").strip() for item in parts[:3]
                    ]
                    if "级行业指数名称" in name:
                        current = "一二三四".index(name[0]) + 1
                    else:
                        label = re.sub(
                            r"(?:行业)?指数$", "", re.sub(r"^中证(?:全指)?", "", name)
                        )
                        actual.append(
                            {
                                "code": c,
                                "name": label,
                                "full": name,
                                "short": short,
                                "level": current,
                                "page": pg,
                            }
                        )
    catalogue()
    guard(actual == DOCUMENT["indices"], "页面所用的行业表与官方附录不一致")
    return len(actual)


def known(days, root):
    prior = sorted(
        p.parent.name
        for p in root.glob("????-??-??/complete.json")
        if p.parent.name < days[-1]
    )
    return prior[-1] if prior else None


def address(code, day, first=FIRST):
    return source.url(code, day, names=SHORT, first=first)


def decode(raw, code, days):
    return source.decode(
        raw,
        code,
        days,
        names=SHORT,
        allow_close_only=True,
        full_names=FULL,
        retrospective_before=ROWS[code].get("launch"),
    )


def _raw(code, days, root, at):
    path = root / days[-1] / (code + ".json")
    info = read(path.with_suffix(".info.json"))
    guard(
        isinstance(info, dict) and isinstance(info.get("received"), str), "行业凭据缺失"
    )
    stamp = parse(info["received"])
    guard(
        local(at) >= stamp
        and source.latest(stamp) == days[-1]
        and info["source"] == address(code, days[-1], days[0])
        and info["sha256"] == sha(path),
        "行业来源、时间或指纹异常 " + code,
    )
    return decode(path.read_bytes(), code, days)


def _fetch(code, day, first):
    return source.fetch(code, day, names=SHORT, first=first)


def collect(day, *, clock=now, getter=_fetch, root=ROOT, progress=False):
    guard(source.latest(clock()) == day, "仅可补取已结束的最近交易日")
    doc_check()
    folder = root / day
    success = folder / "complete.json"
    if success.exists():
        return load(day, clock=clock, root=root)
    all_days = source.sessions(day)
    prior = known(all_days, root)
    anchor = FIRST
    if prior:
        old_ds, old = load(prior, clock=clock, root=root)
        anchor = old_ds[-2]
    days = all_days[all_days.index(anchor) :]
    issues = []
    pending = 0
    for i, c in enumerate(ROWS, 1):
        f = folder / (c + ".json")
        meta = f.with_suffix(".info.json")
        if f.exists() and meta.exists():
            _raw(c, days, root, clock())
            continue
        if pending:
            time.sleep(1.5)
        pending += 1
        start = clock()
        guard(source.latest(start) == day, "交易日变化，退出")
        try:
            raw = getter(c, day, anchor)
        except (subprocess.SubprocessError, OSError) as exc:
            if getattr(exc, "returncode", None) == 22:
                raise ValueError(f"{c} 服务返回 HTTP 错误，已停止") from exc
            if progress:
                print("网络异常", c, type(exc).__name__, flush=True)
            issues.append(c)
            if len(issues) >= 4:
                break
            continue
        t = clock()
        guard(t >= start and source.latest(t) == day, "时钟回拨或已经跨交易日")
        try:
            prices = decode(raw, c, days)
        except (ValueError, KeyError, ArithmeticError, TypeError) as exc:
            if progress:
                try:
                    doc = json.loads(raw)
                    first = doc["data"][0]
                    print(
                        "需确认",
                        c,
                        str(exc)[:98],
                        len(doc["data"]),
                        str(first)[:240],
                        flush=True,
                    )
                except (IndexError, KeyError, ValueError, TypeError):
                    print("无有效数据", c, str(exc)[:98], flush=True)
            issues.append(c)
            if len(issues) >= 4:
                break
            continue
        if prior:
            guard(prices[:2] == old[c][-2:], "行业历史收盘发生修订 " + c)
        write(f, raw, sealed=True)
        write(
            meta,
            {"source": address(c, day, anchor), "received": iso(t), "sha256": sha(f)},
            sealed=True,
        )
        if progress:
            print(
                f"{i}/{len(ROWS)}",
                c,
                NAMES[c],
                len(prices),
                prices[-1] / 100,
                flush=True,
            )
    guard(not issues, "以下指数暂未通过，未发布新报告 " + " ".join(issues))
    guard(source.latest(clock()) == day, "归档时已经跨交易日")
    payload = metadata(root, days, prior)
    for c in ROWS:
        _raw(c, days, root, clock())
    write(success, payload, sealed=True)
    return load(day, clock=clock, root=root)


def metadata(root, days, prior):
    folder = root / days[-1]
    return {
        "first": days[0],
        "last": days[-1],
        "count": len(days),
        "prior": prior,
        "parent": sha(root / prior / "complete.json") if prior else None,
        "catalogue": sha(CATALOGUE),
        "files": {
            f.name: sha(f)
            for c in ROWS
            for f in (folder / (c + ".json"), folder / (c + ".info.json"))
        },
    }


def load(day, *, clock=now, root=ROOT):
    catalogue()
    at = clock()
    guard(source.latest(at) >= day, "行业收盘时间尚未到达")
    dates = source.sessions(day)
    chain = []
    step = day
    while step:
        guard(
            step in dates and (not chain or step < chain[-1][-1]),
            "行业归档衔接日期无效",
        )
        manifest = read(root / step / "complete.json")
        prior = manifest["prior"]
        guard(
            not prior or (prior in dates and prior < step and dates.index(prior) > 0),
            "行业上级归档日期错误",
        )
        recent = dates[(dates.index(prior) - 1 if prior else 0) : dates.index(step) + 1]
        guard(manifest == metadata(root, recent, prior), "行业档案校验失败 " + step)
        chain.append(recent)
        step = prior
    result = {c: [] for c in ROWS}
    for ds in reversed(chain):
        for c, out in result.items():
            increment = _raw(c, ds, root, at)
            if out:
                guard(
                    len(increment) > 2 and out[-2:] == increment[:2],
                    "增量日线不连续 " + c,
                )
                out.extend(increment[2:])
            else:
                out.extend(increment)
    guard(all(len(row) == len(dates) for row in result.values()), "行业历史长度不足")
    return dates, result
