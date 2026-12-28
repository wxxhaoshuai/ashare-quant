"""Build the 29 December research note from dated public receipts and the unchanged paper ledger."""

from collections import Counter
from itertools import combinations

import numpy as np

from alpha import ROOT
from alpha.common import digest, encode, guard, read, sha, write
from alpha.safeguard import KEY, SESSION, SIGNAL, verify_inputs
from audit_closing import HOME, LATER, LATER_HASH, capture
from forward import BENCH, daily
from forward.clock_cn import iso, now
from forward.close_data import SOURCE, verified_close
from forward.journal import Journal
from forward.strategy import NAMES
from ledger import charges, tradable_qty
from market_cycle import report as cycles
from session_news import CATALOG, NEXT, PDF, WINDOWS, verified
from tuesday_flow import overlay
from tuesday_trial import CFG, LOCK, definition

OUT = ROOT / "reports/plan_20261229"
# Link only documents whose local originals and company identifiers have been verified.
NOTES = [
    (
        "600036",
        ["1225750405"],
        "分红实施日期已定",
        "招商银行 A 股每股派 1.043 元（含税）。2027 年 1 月 4 日登记，1 月 5 日除息并派发。周二仍用周一收盘价比较涨跌，两个持有招行的模拟组都不提前计入红利。",
    ),
    (
        "601018",
        ["1225746526"],
        "12 月 29 日股东会登记",
        "宁波港把周二定为 2027 年 1 月 5 日临时股东会的股权登记日，用来确认参会资格。仅凭这份文件不能确认分红或除息，模拟盘不作现金调整。",
    ),
    (
        "603256",
        ["1225743366"],
        "回购结果已公布",
        "本次回购已实施，金额约 9,999 万元，用于员工持股或股权激励。把它当作已发生的事件，次日没有据此安排追买。",
    ),
    (
        "001309",
        ["1225747887"],
        "增资办理完成",
        "与宏祺芯签约并完成工商变更登记。战略合作属于框架协议，尚不能换算成销售订单或新增利润。",
    ),
    (
        "300857",
        ["1225745379", "1225746668"],
        "分开看贷款与担保",
        "控股股东获得不超过 4.5 亿元增持贷款承诺，后续要核实实际买入。公司报告对子公司担保余额约占最近一期经审计净资产的 478.38%，均为合并报表范围内担保。跟踪融资风险。",
    ),
    (
        "601985",
        ["1225748083"],
        "核电项目进展",
        "徐圩一期 2 号机组已浇筑核岛第一罐混凝土，属于工程建设节点。投产时间和后续利润仍需跟踪。",
    ),
    (
        "300308",
        ["1225742734"],
        "回购看交易日期",
        "港交所披露报表列明 12 月 24 日已在深交所回购 79,500 股 A 股。事件已发生，周二另看量价能否延续。",
    ),
    (
        "601919",
        ["1225749189", "1225742707"],
        "回购看证券类别",
        "12 月 28 日回购 169.05 万股 H 股，12 月 24 日也回购了 173.4 万股 H 股。多因子组持有 A 股，不把这两笔计入 A 股买入量。",
    ),
    (
        "601901",
        ["1225743672"],
        "分红日期另看实施公告",
        "三季度方案为每股 0.01 元含税。此公告没有确定登记日，模拟账不提前确认现金。",
    ),
]


def disclosures(held):
    proofs = {}
    pool = {}
    for tag in WINDOWS:
        paths = sorted((CATALOG / tag).glob("*/list.json"))
        first = {}
        history = []
        guard(bool(paths), "缺少已完成的公告目录")
        for path in paths:
            manifest = verified(tag, path)
            history.append(
                {
                    "through": manifest["through"],
                    "file": str(path.relative_to(ROOT)),
                    "sha": sha(path),
                }
            )
            for row in manifest["rows"]:
                if row["code"] in held:
                    key = (row["code"], row["id"], row["date"], row["url"])
                    first[key] = min(first.get(key, row["observed"]), row["observed"])
        local = [
            {**r, "first_seen": first[(r["code"], r["id"], r["date"], r["url"])]}
            for r in manifest["rows"]
            if r["code"] in held
        ]
        for x in local:
            guard(
                x["id"] not in pool or x["code"] == pool[x["id"]]["code"],
                "公告重复标识",
            )
            pool[x["id"]] = x
        proofs[tag] = {
            "through": manifest["through"],
            "rows": len(manifest["rows"]),
            "held": len(local),
            "sha": sha(path),
            "file": str(path.relative_to(ROOT)),
            "scans": history,
        }
    for ident, row in list(pool.items()):
        file = PDF / (ident + ".pdf")
        if not file.is_file():
            continue
        info = read(file.with_suffix(".json"))
        guard(
            info["code"] == row["code"]
            and info["source"] == row["url"]
            and info["sha256"] == sha(file)
            and row["first_seen"] <= info["observed"] <= iso(now()),
            "公告归档与目录不符",
        )
        pool[ident] = {
            **row,
            "filehash": info["sha256"],
            "read": info["observed"],
            "local": str(file.relative_to(ROOT)),
        }
    notes = []
    for code, ids, title, detail in NOTES:
        links = []
        for ident in ids:
            row = pool[ident]
            guard(row["code"] == code and "filehash" in row, "公告原件或公司不符")
            links.append(row)
        notes.append({"code": code, "title": title, "detail": detail, "sources": links})
    return {
        "proofs": proofs,
        "archived": sum("local" in row for row in pool.values()),
        "notes": notes,
        "rows": sorted(pool.values(), key=lambda x: (x["date"], x["id"]), reverse=True),
    }


def market(rows):
    bars, _, meta = daily.read(SIGNAL)
    history = bars[bars.code == BENCH].sort_values("date").tail(120)
    guard(len(history) == 120 and history.date.is_unique, "缺少趋势历史")
    idx = history.tail(20)
    guard(len(idx) == 20 and idx.date.iloc[-1] == SIGNAL, "缺少此前 20 日基准")
    (previous, opening, high, low, last), _, amount = rows[BENCH]
    guard(previous == int(idx.close.iloc[-1]) and high > last > low, "指数价格不符")
    codes = [c for c in rows if c != BENCH]
    cnt = Counter((p[-1] > p[0]) - (p[-1] < p[0]) for p in [rows[c][0] for c in codes])
    guard(sum(cnt.values()) == 300, "成分统计不符")
    return {
        "ref": previous,
        "opening": opening,
        "high": high,
        "low": low,
        "last": last,
        "amount": amount,
        "avg20": float(idx.amount.mean()),
        "ma_fen": {
            str(n): float((history.close.tail(n - 1).sum() + last) / n)
            for n in [5, 20, 60, 120]
        },
        "ret20": float(last / idx.close.iloc[0] - 1),
        "amount_ratio": float(amount / idx.amount.mean()),
        "change": last / previous - 1,
        "up": cnt[1],
        "flat": cnt[0],
        "down": cnt[-1],
        "bar_hash": meta["sha256"],
    }


def crosscheck(prices):
    """The day's unadjusted provider files can be checked with networking disabled."""
    proof_file = HOME / "daily_sources.json"
    if not proof_file.is_file():
        return None
    saved = read(proof_file)
    daily_bars = verified_close(SESSION, sorted(prices), source=SOURCE, fetch=False)
    mismatch = []
    for code, entry in daily_bars["prices"].items():
        row = prices[code][0]
        if (entry["prev"], entry["last"]) != (row[0], row[-1]):
            mismatch.append(code)
    guard(
        saved["day"] == daily_bars["day"] == SESSION
        and saved["paired"] == LATER_HASH
        and saved["sha256"] == daily_bars["sha256"]
        and saved["source"] == SOURCE
        and saved["all"] == len(daily_bars["prices"]) == 301
        and saved["trade"] is False
        and sorted(q[0] for q in saved["differences"]) == sorted(mismatch),
        "独立日线与两处原始报价复算不一致",
    )
    return {
        "total": 301,
        "matched": 301 - len(mismatch),
        "sha": sha(proof_file),
        "source": SOURCE,
    }


def comovement(leaders, rows):
    """Historical co-movement only, using the daily reference for each close."""
    codes = [
        ("sh." if r["code"].startswith("6") else "sz.") + r["code"] for r in leaders
    ]
    guard(codes == ["sh.603256", "sz.301377", "sz.301200"], "产业链观察名单需重核")
    bars, _, _ = daily.read(SIGNAL)
    days = sorted(bars.loc[bars.code.eq(BENCH), "date"].tolist())[-59:]
    part = bars.loc[bars.code.isin(codes) & bars.date.isin(days)].copy()
    guard(
        len(days) == 59
        and days[-1] == SIGNAL
        and part.tradestatus.all()
        and part.preclose.gt(0).all()
        and part.close.gt(0).all(),
        "持仓历史不可比",
    )
    part["change"] = part.close / part.preclose - 1
    daily_returns = part.pivot(index="date", columns="code", values="change").reindex(
        index=days, columns=codes
    )
    daily_returns.loc[SESSION] = [rows[c][0][-1] / rows[c][0][0] - 1 for c in codes]
    guard(
        daily_returns.shape == (60, 3) and np.isfinite(daily_returns.to_numpy()).all(),
        "历史涨跌幅缺失",
    )
    corr = daily_returns.corr()
    pairs = [
        {"a": a[3:], "b": b[3:], "correlation": float(corr.at[a, b])}
        for a, b in combinations(codes, 2)
    ]
    guard(all(-1 <= p["correlation"] <= 1 for p in pairs), "相关性无法计算")
    return {
        "first": days[0],
        "last": SESSION,
        "n": len(daily_returns),
        "down": int(daily_returns.lt(0).all(axis=1).sum()),
        "up": int(daily_returns.gt(0).all(axis=1).sum()),
        "pairs": pairs,
        "returns": [
            {"date": d, **{c[3:]: float(r[c]) for c in codes}}
            for d, r in daily_returns.iterrows()
        ],
    }


def broad(benchmark):
    """Use all four official series from the same trading day, independent of sector delivery."""
    dates, series = cycles.source.load(SESSION)
    cycles.source.check_previous(cycles.DATA, dates, series)
    guard(
        set(series) == set(cycles.CODES)
        and dates[-1] == SESSION
        and dates[-2] == SIGNAL,
        "宽基未对齐",
    )
    out = []
    for code, name in cycles.CODES.items():
        values = series[code]
        latest = cycles.enrich(dates, values)[-1]
        record = read(cycles.DATA / SESSION / (code + ".info.json"))
        if code == "000300":
            guard(
                values[-2:] == [benchmark["ref"], benchmark["last"]]
                and abs(latest["r20"] - benchmark["ret20"]) < 1e-10,
                "指数日线或回报不一致",
            )
        out.append(
            {
                "code": code,
                "name": name,
                "date": latest["day"],
                "close": latest["close"],
                "change": latest["r1"],
                "ret20": latest["r20"],
                "state": cycles.STATES[latest["state"]],
                "confirmed": latest["confirm"],
                "anchor": latest["anchor"],
                "move": latest["move"],
                **record,
            }
        )
    return out


def sectors(benchmark):
    """Keep the official index date distinct from the paper reporting date."""
    source = ROOT / "reports/market_cycle.json"
    board = read(source)
    day = board["day"]
    guard(
        day in (SIGNAL, SESSION) and board == cycles.summary(cycles.payload(day)),
        "无法核对行业快照",
    )
    idx = board["indices"]
    ref = benchmark["last" if day == SESSION else "ref"]
    guard(idx["000300"]["close"] == ref and board["trade"] is False, "官方基准收盘不符")
    if day == SESSION:
        guard(abs(idx["000300"]["r20"] - benchmark["ret20"]) < 1e-10, "20 日涨跌幅不符")
    codes = (
        "000300",
        "H30183",
        "932588",
        "H30166",
        "932083",
        "399986",
        "399975",
        "H30186",
    )
    return {
        "day": day,
        "sha": sha(source),
        "indices": [
            {
                "code": code,
                "name": idx[code]["name"],
                "close": idx[code]["close"],
                "state": cycles.STATES[idx[code]["state"]],
                "change": idx[code]["r1"],
                "ret20": idx[code]["r20"],
                "source": board["sources"][code]["source"],
            }
            for code in codes
        ],
    }


def assemble():
    guard(NEXT == "2026-12-29" and verify_inputs() == 29, "版本不符")
    with Journal().snapshot() as j:
        s = j.state()
        plan = j.plan()
        audit = j.verify()
    guard(
        s["key"] == KEY
        and s["session"] == s["day"] == SESSION
        and s["policy"]["paper_only"]
        and audit["fills"] == 78
        and audit["max_error_fen"] == 0,
        "须基于首日完整成交",
    )
    at, sources, rejected = capture(LATER, LATER_HASH, plan)
    guard(not any(rejected.values()), "盘后两处行情不全")
    prices = sources["sina"]
    confirmed = s["confirmed"]["day"] == SESSION
    item = s["closes"][-1] if confirmed else {}
    if confirmed:
        guard(
            all(prices[c][0][-1] == v for c, v in s["confirmed"]["prices"].items()),
            "与已核收盘不符",
        )
    groups = {}
    accounts = {}
    positions = {}
    for arm in s["policy"]["profiles"]:
        b = s["books"][arm]
        for c, pos in b["positions"].items():
            company = plan["stocks"][c]
            (ref, opening, high, low, close), _, amount = prices[c]
            guard(ref == company["close"] and pos["qty"] > 0, "证券前收或数量异常")
            security = positions.setdefault(
                c[3:],
                {
                    "code": c[3:],
                    "name": company["name"],
                    "industry": company["industry"],
                    "opening": opening,
                    "high": high,
                    "low": low,
                    "close": close,
                    "change": close / ref - 1,
                    "amount_ratio": amount / company["adv20"],
                    "books": {},
                },
            )
            value = close * pos["qty"]
            security["books"][arm] = {
                "qty": pos["qty"],
                "value": value,
                "pnl": value - pos["cost"],
            }
        held = [r for r in positions.values() if arm in r["books"]]
        held.sort(key=lambda r: (-r["books"][arm]["pnl"], r["code"]))
        equity = b["cash"] + sum(r["books"][arm]["value"] for r in held)
        pnl = sum(r["books"][arm]["pnl"] for r in held)
        guard(
            equity == s["start"] + pnl
            and (not confirmed or equity == item["books"][arm]["equity"]),
            "持仓权益不符",
        )
        accounts[arm] = {
            "name": NAMES[arm],
            "pnl": pnl,
            "equity": equity,
            "count": len(held),
            "weight": 1 - b["cash"] / equity,
            "fees": b["fees"],
        }
        if arm == "defensive":
            continue
        batch = (
            held[:3]
            if arm == "price"
            else sorted(
                [r for r in held if r["industry"].startswith("J")],
                key=lambda r: r["code"],
            )
        )
        guard(len(batch) == (3 if arm == "price" else 8), "观察组数量异常")
        group = []
        for r in batch:
            c = r["code"]
            data = r["books"][arm]
            n = tradable_qty(
                ("sh." if c.startswith("6") else "sz.") + c, data["qty"] // 3
            )
            cut = n * r["close"]
            group.append(
                {
                    "code": c,
                    "name": r["name"],
                    "close": r["close"],
                    "change": r["change"],
                    "liquidity": r["amount_ratio"],
                    "qty": data["qty"],
                    "pnl": data["pnl"],
                    "reduce": n,
                    "gross": cut,
                    "fee": charges(NEXT, cut, True, s["policy"]).total,
                }
            )
        groups[arm] = {
            "rows": group,
            "pnl": sum(r["pnl"] for r in group),
            "value": sum(r["books"][arm]["value"] for r in batch),
            "threshold": CFG["groups"][arm],
        }
    guard(
        len(positions) == 43 and sum(a["count"] for a in accounts.values()) == 59,
        "持仓数量异常",
    )
    seal = None
    if LOCK.is_file():
        frozen = read(LOCK)
        spec = definition(s, plan)
        guard(frozen["spec"] == spec and frozen["digest"] == digest(spec), "计划已变化")
        for arm, group in groups.items():
            guard(
                {r["code"]: r["reduce"] for r in group["rows"]}
                == {k[3:]: n for k, n in spec["limits"][arm].items()},
                "对照股数不符",
            )
        seal = {"at": frozen["created"], "digest": frozen["digest"]}
    public = disclosures(positions)
    overview = market(prices)
    return {
        "asof": iso(now()),
        "session": NEXT,
        "signal": SIGNAL,
        "prior": SESSION,
        "trade": False,
        "sealed": seal,
        "journal": audit,
        "prices_at": iso(at),
        "source_hash": LATER_HASH,
        "daily_proof": crosscheck(prices),
        "settlement": {k: item[k] for k in ("received", "source")}
        if confirmed
        else None,
        "market": overview,
        "broad": broad(overview),
        "sectors": sectors(overview),
        "leaders": comovement(groups["price"]["rows"], prices),
        "accounts": accounts,
        "groups": groups,
        "settings": CFG,
        "positions": positions,
        "news": public,
        "funding": overlay(plan, prices, positions),
        "held_up": sum(r["change"] > 0 for r in positions.values()),
        "held_down": sum(r["change"] < 0 for r in positions.values()),
        "source_file": str(LATER.relative_to(ROOT)) + "/sources.json",
    }


def publish(package, destination=OUT):
    template = (ROOT / "tuesday_brief.html").read_text()
    guard(template.count("/*PACKAGE*/") == 1, "模板不完整")
    body = encode(package).decode().replace("<", r"\u003c").replace(">", r"\u003e")
    write(destination.with_suffix(".json"), package)
    write(destination.with_suffix(".html"), template.replace("/*PACKAGE*/", body))


if __name__ == "__main__":
    bundle = assemble()
    publish(bundle)
    print(
        OUT.with_suffix(".html"),
        bundle["asof"],
        bundle["settlement"],
        len(bundle["news"]["rows"]),
        bool(bundle["sealed"]),
    )
