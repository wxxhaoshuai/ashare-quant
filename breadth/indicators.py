"""Closing observations. Keep independent market snapshots apart from the CSI 300 simulation."""

import json
from collections import defaultdict
from datetime import datetime
from urllib.request import urlopen

import numpy as np

from growth.inputs import market
from ingest import DATA, ROOT, SHANGHAI, write_json
from ledger import price_limits
from reconcile import checked
from universe import blocked

ARCHIVE = DATA / "breadth"
URL = (
    "https://push2.eastmoney.com/api/qt/ulist.np/get?"
    "secids=1.000001,0.399106,0.399107,1.000688,0.399006&fields=f2,f3,f12,f14,f6,f104,f105,f106,f124"
)
SCOPE = {"000001": "上证指数", "399106": "深证综指", "399006": "创业板指"}


def diagnostics(up, down, flat, change):
    checked(
        all(type(v) is int and v >= 0 for v in (up, down, flat))
        and up + down + flat > 0,
        "invalid breadth",
    )
    n = up + down + flat
    return {
        "up": up,
        "down": down,
        "flat": flat,
        "n": n,
        "ratio": up / n,
        "net": up - down,
        "divergence": change > 0 and up < down,
    }


def snapshot(raw, day):
    checked(raw["rc"] == 0, "invalid source")
    stocks = raw["data"]["diff"]
    table = {r["f12"]: r for r in stocks}
    checked(
        len(table) == len(stocks) and SCOPE.keys() <= table.keys(),
        "incomplete or duplicate index",
    )
    result = {}
    for code, name in SCOPE.items():
        r = table[code]
        time = datetime.fromtimestamp(r["f124"], SHANGHAI)
        checked(
            time.date().isoformat() == day
            and time.hour >= 15
            and r["f14"] == name
            and r["f2"] > 0
            and abs(r["f3"]) < 3000,
            "wrong date, session or index",
        )
        x = diagnostics(r["f104"], r["f105"], r["f106"], r["f3"])
        checked(x["n"] >= (500 if code == "399006" else 1000), "suspicious coverage")
        result[code] = dict(
            **x, change=r["f3"] / 10000, close=r["f2"] / 100, time=time.isoformat()
        )
    # Overlapping segments (e.g. ChiNext) must not be counted twice.
    sh, sz = result["000001"], result["399106"]
    all_counts = {key: sh[key] + sz[key] for key in ("up", "down", "flat")}
    return dict(
        date=day,
        **diagnostics(**all_counts, change=result["399006"]["change"]),
        markets=result,
    )


def fetch():
    now = datetime.now(SHANGHAI)
    day = now.date().isoformat()
    checked(now.hour >= 15 and now.weekday() < 5, "请在交易日 15 点后采集")
    with urlopen(URL, timeout=12) as s:
        raw = json.loads(s.read(100000))
    row = snapshot(raw, day)
    path = ARCHIVE / (day + ".json")
    if path.exists():
        old = snapshot(json.loads(path.read_bytes()), day)
        for code in SCOPE:
            checked(
                all(
                    old["markets"][code][k] == v
                    for k, v in row["markets"][code].items()
                    if k != "time"
                ),
                "本日快照有修订，保留原记录待核对",
            )
    else:
        write_json(path, raw)


def archived():
    return [
        snapshot(json.loads(p.read_bytes()), p.stem)
        for p in sorted(ARCHIVE.glob("????-??-??.json"))
    ]


def observe(m, day):
    p = m.panel
    t = p.t[day]
    names = m.universe.members(day, day)
    checked(
        len(set(names)) == len(names) == 300 and all(p.close(t, c) > 0 for c in names),
        "missing constituent",
    )
    j = p.eligible(t, names, m.cfg)
    n = len(j)
    checked(n >= 200 and (p.prev[t, j] > 0).all(), "insufficient valid quotes")
    close = p.c[t, j]
    prev = p.prev[t, j]
    z = p.c[t - 59 : t + 1, j] * p.factor[t - 59 : t + 1, j]
    checked(np.isfinite(z).all() and (z > 0).all(), "adjusted series")
    change = float(m.index.at[day, "000300"] / m.index.at[m.days[t - 1], "000300"] - 1)
    counts = diagnostics(
        int((close > prev).sum()),
        int((close < prev).sum()),
        int((close == prev).sum()),
        change,
    )
    ma20 = z[-1] > z[-20:].mean(axis=0) * (1 + 1e-12)
    ma60 = z[-1] > z.mean(axis=0) * (1 + 1e-12)
    # Use the project's historical price rules only within its eligible, seasoned universe.
    lo, hi = np.array(
        [price_limits(p.codes[c], day, int(p.prev[t, c]), False) for c in j]
    ).T
    groups = defaultdict(list)
    industries = m.industry(day)
    for c, vote in zip(j, ma20, strict=True):
        name = industries.get(p.codes[c])
        if isinstance(name, str) and name.strip():
            groups[name].append(vote)
    eligible = {k for k, v in groups.items() if len(v) >= 3}
    strong = {k for k in eligible if 2 * sum(groups[k]) > len(groups[k])}
    checked(eligible, "no industry coverage")
    result = dict(
        date=day,
        change=change,
        **counts,
        above20=int(ma20.sum()),
        above60=int(ma60.sum()),
        ma20=float(ma20.mean()),
        ma60=float(ma60.mean()),
        high20=int((z[-1] > z[-20:-1].max(axis=0) * (1 + 1e-12)).sum()),
        low20=int((z[-1] < z[-20:-1].min(axis=0) * (1 - 1e-12)).sum()),
        limit_up=int((close == hi).sum()),
        limit_down=int((close == lo).sum()),
        industries=len(eligible),
        strong=len(strong),
    )
    return result, strong


def history():
    m = market()
    rows = []
    last = []
    for day in m.days:
        if day < "2016-12-30":
            continue
        if blocked(day):
            last.clear()
            continue
        row, strong = observe(m, day)
        last = [*last[-2:], strong]
        row["persistent"] = len(set.intersection(*last)) if len(last) == 3 else None
        rows.append(row)
    checked(rows[-1]["date"] == "2024-12-31", "development only")
    weekly = ROOT / "artifacts/regime/result.json"
    if weekly.exists():
        by_date = {r["date"]: r for r in rows}
        for w in json.loads(weekly.read_bytes())["weeks"]:
            r = by_date[w["signal"]]
            checked(
                (r["above60"], r["n"]) == (w["above"], w["eligible"]),
                "weekly mismatch " + w["signal"],
            )
    return rows
