"""Manual market check. No portfolio, signal journal, network listener or order methods.

An intraday reading is a sensitivity interval using yesterday's eligible universe.
Only a completed close can supply an archived historical observation.
"""

from collections import Counter
from dataclasses import dataclass
from math import ceil, sqrt
from time import monotonic

import numpy as np

from adapt import STATES, router
from alpha.common import guard, read
from forward import BENCH, daily, quotes, scores
from forward.clock_cn import (
    LIVE,
    PHASE,
    iso,
    local,
    now,
    parse,
    phase,
    shift,
    trading,
    weekly,
)
from forward.execution import check_quote
from regime import RULES
from regime.state import classify, observe

SOURCES = ("tencent", "sina")
MAX_AGE = 25
MIN_RATIO = 0.90


@dataclass(frozen=True)
class Basis:
    day: str
    sha256: str
    universe: tuple[str, ...]
    close: dict[str, int]
    prior59: dict[str, float]
    index: tuple[int, ...]
    observed: dict


def most_recent(dt):
    stamp = local(dt)
    key = stamp.date().isoformat()
    guard(phase(stamp) != "unknown", "当前日期超出已核准日历")
    days = sorted(
        path.parent.name
        for path in daily.BASE.glob("????-??-??/manifest.json")
        if path.parent.name < key
        or (path.parent.name == key and phase(stamp) == "after")
    )
    guard(bool(days) and trading(days[-1]), "未找到已完成的交易日快照")
    return days[-1]


def base(day, at):
    guard(trading(day) and day + "T15:00:00" <= iso(at)[:19], "不得使用未收盘日")
    frame, roster, meta = daily.read(day)
    guard(meta["day"] == day and parse(meta["created"]) <= at, "行情生成时间晚于观察")
    dates, idx, stocks = scores._validate(day, frame, roster, meta)
    m = scores._context(dates, idx, stocks, roster, meta["industry_day"])
    row = observe(m, day, read(RULES))
    t = len(m.days) - 1
    p = m.panel
    universe = tuple(sorted(roster.code))
    j = p.eligible(t, universe, m.cfg)
    prices = p.c[t - 58 : t + 1, j] * p.factor[t - 58 : t + 1, j] / p.factor[t, j]
    guard(
        prices.shape == (59, len(j))
        and np.isfinite(prices).all()
        and (prices > 0).all()
        and row["eligible"] == len(j)
        and len(universe) == 300,
        "广度基数无效",
    )
    close = {p.codes[i]: int(p.c[t, i]) for i in j}
    costs = {p.codes[i]: float(prices[:, n].sum()) for n, i in enumerate(j)}
    return Basis(
        day,
        meta["sha256"],
        universe,
        close,
        costs,
        tuple(int(v) for v in idx.iloc[-120:]),
        row,
    )


def after_index(previous, mark, rules):
    x = np.array([*previous[-119:], mark], dtype=float)
    guard(
        len(x) == 120
        and (x > 0).all()
        and rules["trend"] == 120
        and rules["breadth"] == 60
        and rules["short"] == 20,
        "指数窗口或阈值变化",
    )
    changes = x[-20:] / x[-21:-1] - 1
    return {
        "gap": float(x[-1] / x.mean() - 1),
        "change": float(x[-1] / x[-21] - 1),
        "drop": float(1 - x[-1] / x[-60:].max()),
        "vol": float(changes.std(ddof=1) * sqrt(rules["years_sessions"])),
    }


def _state(d):
    return router.regime(d["state"], *(d[f] for f in router.METRICS))


def boundary(previous):
    # Equality stays in drawdown stress. An index tick is 0.01 point.
    high = max(previous[-59:])
    return 9 * high // 10 + 1


def observed(basis):
    r = basis.observed
    mark = boundary(basis.index)
    return {
        "date": basis.day,
        "weekly": weekly(basis.day),
        "state": _state(r),
        "index": basis.index[-1],
        "above": int(r["above"]),
        "eligible": int(r["eligible"]),
        "observed": {f: float(r[f]) for f in router.METRICS},
        "next_session": shift(basis.day),
        "next_drop_clear": mark,
        "next_move": mark / basis.index[-1] - 1,
        "source": basis.sha256,
        "trade": False,
    }


def quote_pair(basis, provider_rows, code, at):
    last = basis.index[-1] if code == BENCH else basis.close[code]
    pair = []
    for source in SOURCES:
        q = provider_rows[source].get(code)
        if q is None or q.code != code or q.source != source:
            return None, "缺报价或来源不符"
        why = check_quote(q, at, {"max_quote_age": MAX_AGE})
        if why:
            return None, why
        if abs(q.prev - last) > int(code == BENCH):
            return None, "前收或除权待核"
        pair.append(q)
    a, b = pair
    if abs((parse(a.stamp) - parse(b.stamp)).total_seconds()) > 12:
        return None, "两源时间差过大"
    # Avoid pretending that one quote is the correct price if vendors differ.
    gap = abs(a.last - b.last)
    if gap > max(1, (min(a.last, b.last) * (10 if code == BENCH else 30)) // 10000):
        return None, "两源价格差过大"
    return (min(a.last, b.last), max(a.last, b.last)), ""


def infer(basis, snapshots, at):
    guard(
        phase(at) in LIVE
        and shift(basis.day) == iso(at)[:10]
        and set(snapshots) == set(SOURCES),
        "盘中判断需要紧邻上个交易日的完整收盘和当日双源",
    )
    index, error = quote_pair(basis, snapshots, BENCH, at)
    seen = above = 0
    skip = Counter()
    for code in basis.close:
        bounds, flag = quote_pair(basis, snapshots, code, at)
        if not flag:
            yes = {60 * v > (basis.prior59[code] + v) * (1 + 1e-12) for v in bounds}
            if len(yes) == 1:
                above += int(yes.pop())
                seen += 1
                continue
            flag = "均线两侧报价分歧"
        skip[flag] += 1
    n = len(basis.close)
    guard(200 <= n <= 300 and sum(skip.values()) == n - seen, "固定观察池数量异常")
    bounds = (above / n, 1 - (seen - above) / n)
    out = {
        "at": iso(at),
        "basis": basis.day,
        "status": "uncertain",
        "state": None,
        "seen": seen,
        "all": n,
        "unknown": dict(skip),
        "breadth": list(bounds),
        "index_range": list(index) if index else None,
        "possibilities": [],
        "trade": False,
    }
    if error or seen < ceil(MIN_RATIO * n):
        out["reason"] = "指数" + error if error else "双源有效覆盖低于90%"
        return out
    choices = set()
    rules = read(RULES)["rules"]
    guard(index[1] - index[0] <= 1500, "基准差异超出可核范围")
    # Breadth changes the decision only across the registered 40% and 60% boundaries.
    levels = {
        bounds[0],
        bounds[1],
        *[b for b in (0.4, 0.5, 0.6) if bounds[0] <= b <= bounds[1]],
    }
    for mark in range(index[0], index[1] + 1):
        metrics = after_index(basis.index, mark, rules)
        for value in levels:
            current = {**metrics, "breadth": value}
            kind, _ = classify(**current, rules=rules)
            choices.add(_state({**current, "state": kind}))
    out["possibilities"] = sorted(choices)
    if len(choices) == 1:
        out.update(
            status="preview",
            state=next(iter(choices)),
            reason="按上一收盘的固定股票池估算",
        )
    else:
        out["reason"] = "数据分歧或缺口可能改变行情分类"
    return out


def read_once(*, request=False, clock=now, get=quotes.fetch):
    start = local(clock())
    basis = base(most_recent(start), start)
    item = observed(basis)
    actual = local(clock())
    segment = phase(actual)
    item.update(phase=PHASE[segment], checked=iso(actual), intraday=None)
    if actual < start or actual.date() != start.date():
        item["reason"] = "时钟回拨或日期变化，取消本次观察"
        return item
    if not request or segment not in LIVE or phase(start) != segment:
        item["reason"] = (
            "只查收盘档案" if not request else "不在同一连续竞价时段，没有请求盘中行情"
        )
        return item
    if shift(basis.day) != iso(actual)[:10]:
        item["reason"] = "缺紧邻上一个交易日的完整本机收盘，不用更早的价格替代"
        return item
    symbols = [BENCH, *basis.universe]
    guard(len(symbols) == len(set(symbols)) == 301, "需完整公开成分与基准")
    results = {}
    previous = actual
    # The quote client splits long symbol lists. Hand it one batch at a time
    # so even a session boundary during a network call stops further requests.
    cutoff = actual.replace(
        hour=11 if segment == "am" else 14,
        minute=30 if segment == "am" else 57,
        second=0,
        microsecond=0,
    )
    for name in SOURCES:
        deadline = monotonic() + 4.0
        group = results[name] = {}
        for pos in range(0, len(symbols), quotes.BATCH):
            before = local(clock())
            if (
                before < previous
                or phase(before) != segment
                or before.date() != actual.date()
            ):
                item["reason"] = "时钟回拨或交易时段发生变化，取消本次观察"
                return item
            previous = before
            timeout = min(
                deadline - monotonic(), (cutoff - before).total_seconds() - 0.2
            )
            if timeout <= 0.05:
                item["reason"] = "临近时段结束或行情等待超时，取消本次观察"
                return item
            batch = symbols[pos : pos + quotes.BATCH]
            chunk, issues = get(batch, timeout=timeout, provider=name)
            end = local(clock())
            if end < previous or phase(end) != segment or end.date() != actual.date():
                item["reason"] = "时钟回拨或交易时段发生变化，取消本次观察"
                return item
            previous = end
            guard(set(chunk) <= set(batch), "行情包含未请求的代码")
            group.update(chunk)
            # Authentication, rate limiting or an in-flight request must end the round.
            if any(
                any(
                    token in issue
                    for token in (
                        "HTTP 401",
                        "HTTP 403",
                        "HTTP 429",
                        "网络超时",
                        "上次请求尚未结束",
                    )
                )
                for issue in issues
            ):
                item["reason"] = "行情请求受限或超时，取消本次观察"
                return item
    end = local(clock())
    if end < previous or phase(end) != segment or end.date() != actual.date():
        item["reason"] = "时钟回拨或交易时段发生变化，取消本次观察"
        return item
    item.update(intraday=infer(basis, results, end), checked=iso(end))
    return item


def display(result):
    r = result
    d = r["observed"]
    phase_name = r["phase"]
    print(f"{r['checked']} · {phase_name} · 只读行情观察")
    print(
        f"上次完整档案 {r['date']} · 沪深300 {r['index'] / 100:.2f} 点 · {STATES[r['state']]}"
    )
    print(
        f"距 60 日高点回落 {d['drop']:.2%} · 站上 60 日均线 {r['above']}/{r['eligible']} · 近 20 日涨跌 {d['change']:+.2%}"
    )
    print(
        f"{r['next_session']} 指数达到 {r['next_drop_clear'] / 100:.2f} 点时，单项高点回落条件解除。仍须核对波动和广度。"
    )
    live = r["intraday"]
    if live is None:
        print(r["reason"])
    else:
        title = STATES[live["state"]] if live["status"] == "preview" else "无法判断"
        print(f"盘中估算 · {title} · {live['reason']}")
        print(
            f"双源有效 {live['seen']}/{live['all']} · 广度范围 {live['breadth'][0]:.2%} 至 {live['breadth'][1]:.2%}"
        )
        if live["unknown"]:
            print("未确定项", "、".join(f"{k} {v}" for k, v in live["unknown"].items()))
    print("盘中估算不替代周末决策，不下载持仓，不写入账户，不生成委托。")


def command(args):
    import json
    import sys

    try:
        answer = read_once(request=args.quotes)
        if args.json:
            print(json.dumps(answer, ensure_ascii=False, allow_nan=False))
        else:
            display(answer)
        if args.quotes and answer["phase"] in {PHASE[t] for t in LIVE}:
            current = answer["intraday"]
            if current is None or current["status"] != "preview":
                return 2
        return 0
    except (
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        AssertionError,
        TypeError,
    ) as exc:
        print("无法判断，行情或时钟需核实。", str(exc)[:150], file=sys.stderr)
        return 1
