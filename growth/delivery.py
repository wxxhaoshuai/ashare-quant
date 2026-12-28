"""Read back user-facing exports, recompute thresholds and compare with the reconciliation archive."""

import base64
import csv
import io
import json
from decimal import Decimal

import numpy as np

from growth import OUT, cashout, episode
from growth.design import design, load
from ingest import ROOT, sha
from reconcile import checked

ROWS = {
    "growth_windows.csv": 1971,
    "growth_continuous.csv": 27,
    "growth_cushion.csv": 1332,
    "growth_goal_exit.csv": 3285,
    "growth_open_risk.csv": 3330,
}
FILES = set(ROWS) | {"growth.html", "growth.md", "growth_overlap.json"}
MODES = {"标准成本": "standard", "双倍成本": "double", "只用已有现金": "prefunded"}


def flag(b):
    return "是" if b else "否"


def money(value):
    n = Decimal(value) * 100
    checked(n.is_finite() and n == int(n), "CSV money precision")
    return int(n)


def audit_csv(name, text, archive):
    checked(text.startswith("\ufeff"), f"{name} missing UTF-8 signature")
    items = csv.DictReader(io.StringIO(text[1:]))
    checked(len(set(items.fieldnames)) == len(items.fieldnames), "duplicate column header")
    seen = set()
    for item in items:
        checked(None not in item and None not in item.values(), f"shifted column in {name}")
        spec = item.get("策略") or item["减仓方案"]
        qkey = spec, MODES[item["执行情形"]], item["起点收盘日"], item["期末交易日"]
        checked(qkey not in seen and qkey in archive, f"duplicate or absent dates {qkey}")
        seen.add(qkey)
        ref, alt, detail, obs = archive[qkey]
        full = ref["key"] == "full"
        if name in ["growth_windows.csv", "growth_continuous.csv"]:
            checked(
                full == (name == "growth_continuous.csv")
                and money(item["期末权益_元"]) == ref["end_fen"]
                and float(item["净收益率"]) == ref["total"]
                and float(item["最大回撤"]) == ref["drawdown"]
                and money(item["交易费用_元"]) == ref["cost_fen"]
                and item["本窗口同时达标"] == ("" if full else flag(ref["hit"])),
                "different primary CSV",
            )
        elif name == "growth_cushion.csv":
            checked(
                money(item["减仓后期末权益_元"]) == ref["end_fen"]
                and float(item["减仓后最大回撤"]) == ref["drawdown"]
                and item["减仓后两年达标"] == ("" if full else flag(ref["hit"])),
                "different budget CSV",
            )
        elif name == "growth_goal_exit.csv":
            checked(
                not full
                and item["触发退出信号日"] == detail.get("signal", "")
                and item["首次尝试卖出日"] == detail.get("date", "")
                and money(item["原期末权益_元"]) == ref["end_fen"]
                and money(item["尝试退出后期末权益_元"]) == alt["end_fen"]
                and item["尝试退出后两年达标"] == flag(alt["hit"]),
                "different weekly exit CSV",
            )
            if detail:
                checked(money(item["触发后期末现金_元"]) == detail["end_cash_fen"], "cash after exit")
        elif name == "growth_open_risk.csv":
            checked(
                float(item["含开盘最大回撤"]) == obs["drawdown"]
                and float(item["日线保守上界"]) == obs["upper"]
                and money(item["高点权益_元"]) == obs["high_fen"]
                and money(item["低点权益_元"]) == obs["low_fen"],
                "different risk envelope",
            )
            if not full:
                recent = detail.get("risk", obs)
                checked(
                    float(item["退出后含开盘回撤"]) == recent["drawdown"]
                    and item["退出后含开盘达标"] == flag(alt["doubled"] and recent["within"]),
                    "exit risk gate",
                )
    checked(len(seen) == ROWS[name], f"{name} unexpected row count {len(seen)}")
    return len(seen)


def verify_exit_paths(payload, study):
    """Rebuild both branches from the exported page, including every unused exit rule."""
    dates = payload["dates"]
    counts = 0
    triggered = 0

    def decode(v):
        return np.frombuffer(base64.b64decode(v, validate=True), dtype="<u4").astype("int64")

    seen = set()
    for spec in payload["exit_diagnostic"]:
        key = spec["id"]
        checked(key not in seen, "duplicate exit scheme")
        seen.add(key)
        saved = study["results"].get(key) or study["cushion"]["results"][key]
        for mode, opts in spec["modes"].items():
            q = study["goal_exit"]["results"][key][mode]
            events = {e["key"]: e for e in opts["events"]}
            unchanged = {e["key"]: e for e in opts["unchanged"]}
            checked(
                len(opts["events"]) + len(opts["unchanged"]) == 73 == len(set(events) | set(unchanged))
                and set(events) == set(q["details"]),
                "exit scope",
            )
            originals = saved[mode]["trials"]
            for index, (a, b) in enumerate(zip(originals, q["trials"], strict=True), 1):
                k = b["key"]
                checked(k == a["key"], "exit time mismatch")
                e = events.get(k) or unchanged[k]
                start = e["start"]
                if k in events:
                    info = q["details"][k]
                    old = decode(e["original"])
                    first = e["first"]
                    tail = decode(e["replacement"])
                    new = np.r_[old[:first], tail]
                    checked(
                        first > 0
                        and dates[start + first] == e["date"] == info["date"]
                        and dates[start + first - 1] == e["signal"] == info["signal"]
                        and old[first - 1] == e["prior_fen"] >= 200_000_000
                        and e["before"] == old[-1]
                        and tail.tolist() == info["daily"],
                        "exit changed",
                    )
                    risk = info["risk"]
                    triggered += 1
                else:
                    checked(
                        a == b and e["index"] == index and e["touch"] == a["touch"], "unexpected exit"
                    )
                    source = e["original"] or payload["results"][key][mode]["rows"][index]["path"]
                    old = new = decode(source)
                    risk = study["open_risk"][key][mode]["marks"][k]
                checked(
                    dates[start] == a["anchor"]
                    and dates[start + len(new) - 1] == b["last"]
                    and a["days"] + 1 == len(old) == len(new)
                    and old[0] == 100_000_000
                    and a["end_fen"] == old[-1]
                    and b["end_fen"] == new[-1] == e["after"]
                    and risk["drawdown"] == e["open_dd"]
                    and risk["upper"] == e["upper"],
                    "incorrect comparison of exit accounts",
                )
                for equity, row in [(old, a), (new, b)]:
                    high = np.maximum.accumulate(equity)
                    checked(((high - equity) / high).max() == row["drawdown"], "exit path drawdown")
                checked(
                    e["hit"] == b["hit"]
                    and e["drawdown"] == b["drawdown"]
                    and (
                        (k in opts["postOpen"]["hits"]) == (new[-1] >= 200_000_000 and risk["within"])
                    ),
                    "exit qualification",
                )
                counts += 1
    checked(counts == 3285, "not all two-year starts are viewable")
    return dict(pairs=counts, triggered=triggered, unchanged=counts - triggered)


def verify(contents, study):
    checked(set(contents) == FILES, "missing user export")
    plan = design()
    archive = {}
    for bucket, arms in cashout.comparisons(plan).items():
        sources = study if bucket == "accounts" else study["cushion"]
        for spec in arms:
            k = spec["id"]
            for mode in plan["scenarios"]:
                q = sources["results"][k][mode]
                exit_book = study["goal_exit"]["results"][k][mode]
                for i, row in enumerate([q["full"], *q["trials"]]):
                    ref = spec["name"], mode, row["anchor"], row["last"]
                    alt = exit_book["trials"][i - 1] if i else None
                    extra = exit_book["details"].get(row["key"], {})
                    obs = study["open_risk"][k][mode]["marks"][row["key"]]
                    checked(ref not in archive, "ambiguous report record")
                    archive[ref] = row, alt, extra, obs
    checked(len(archive) == 3330, "unexpected number of ledgers")
    sizes = {name: audit_csv(name, contents[name], archive) for name in ROWS}
    html = contents["growth.html"]
    marker = "const D="
    checked(
        html.count(marker) == 1 and "/*EXITVIEW*/" not in html and "/*GROWTH*/" not in html,
        "not a built dashboard",
    )
    payload, _ = json.JSONDecoder().raw_decode(html.split(marker, 1)[1])
    overlap = json.loads(contents["growth_overlap.json"])
    checked(
        overlap == payload["episodes"] and overlap["after_selection"] and not overlap["applied"],
        "unmatched overlap file",
    )
    for k, group in study["open_risk"].items():
        for mode, states in group.items():
            entry = overlap["results"][k][mode]
            checked(entry["hits"] == states["exit_test"]["hits"], "inconsistent qualifying starts")
            if (w := entry["interval"]) is not None:
                series = w["band"]
                n = len(entry["hits"])
                checked(
                    n > 1
                    and len(w["accounts"]) == n
                    and w["pairs"] == n * (n - 1) // 2
                    and all(len(x) == w["sessions"] + 1 and x[0] == 0 for x in series.values())
                    and w["gain"] == series["middle"][-1]
                    and w["benchmark"] == series["index"][-1]
                    and all(
                        lo <= mid <= hi
                        for lo, mid, hi in zip(
                            series["low"], series["middle"], series["high"], strict=True
                        )
                    )
                    and 0 <= w["common_equity"] <= 1,
                    "invalid shared interval",
                )
    checked(
        payload["plan"] == plan
        and payload["schedule"] == study["schedule"]
        and len(payload["exit_diagnostic"]) == 15
        and len(payload["budget"]) == 3,
        "dashboard scope",
    )
    books = 0
    for spec in plan["strategies"]:
        k = spec["id"]
        for mode in plan["scenarios"]:
            group = payload["results"][k][mode]
            checked(group["summary"] == study["results"][k][mode]["summary"], "incorrect summary")
            for row, trial in zip(group["rows"], payload["schedule"], strict=True):
                path = np.frombuffer(base64.b64decode(row["path"], validate=True), dtype="<u4").astype(
                    "int64"
                )
                dates = payload["dates"][row["start"] : row["start"] + len(path)]
                rec, _, _, risk = archive[spec["name"], mode, trial["anchor"], trial["last"]]
                peak = np.maximum.accumulate(path)
                dd = (peak - path) / peak
                checked(
                    path[0] == 100_000_000
                    and path[-1] == rec["end_fen"] == row["end_fen"]
                    and len(path) == rec["days"] + 1
                    and dates[0] == trial["anchor"]
                    and dates[1] == trial["first"]
                    and dates[-1] == trial["last"]
                    and dd.max() == row["drawdown"] == rec["drawdown"]
                    and row["openRisk"] == risk,
                    "bad chart dates, money or risk",
                )
                if trial["key"] != "full":
                    gate = bool(path[-1] >= 200_000_000 and np.all((peak - path) * 4 <= peak))
                    checked(row["hit"] == gate == rec["hit"], "inconsistent target in dashboard")
                books += 1
    checked(books == 1998, "incomplete chart archive")
    return dict(csv=sizes, charts=books, exit_paths=verify_exit_paths(payload, study))


def saved(study):
    receipt = load(OUT / "report.json")
    folder = ROOT / "reports"
    checked(
        receipt["id"] == load(OUT / "completed.json")["id"] and set(receipt["files"]) == FILES,
        "wrong report",
    )
    checked(all(sha(folder / f) == h for f, h in receipt["files"].items()), "published file changed")
    audit = episode.calculate(OUT / receipt["id"][:20], study, design())
    checked(audit == load(folder / "growth_overlap.json"), "holdings overlap has changed")
    result = verify({p: (folder / p).read_bytes().decode("utf-8") for p in FILES}, study)
    checked(result == receipt["review"], "changed dashboard checks")
    print("导出内容与审计账本一致", result)
    return result
