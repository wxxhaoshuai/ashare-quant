"""Fixed-vintage study. Validation replays the ledger and never re-scores an announcement."""

import json

from growth.design import load
from growth.report import atomic
from ingest import ROOT, sha
from quality import ARMS, HOME, LOCK, OUT, READS, SCOPES, plan
from quality.account import GOAL, runs
from quality.diagnostics import COMPARISONS, control, persistence
from quality.intraday import sensitivity
from quality.market import history
from quality.reading import SEAL
from quality.snapshot import SAVED_DB, SAVED_RECORD, freeze_source, record_path
from quality.study import analyze, before_returns, table, with_outcomes
from reconcile import checked
from surprise import digest
from surprise.build import RECORD

RESULT = OUT / "replay.json"
CHECKS = OUT / "completed.json"
PUBLICATION = OUT / "exports.json"


def sources():
    paths = [
        *HOME.glob("*.json"),
        *READS.glob("*.txt"),
        *READS.glob("*.json"),
        *(
            p
            for p in HOME.glob("*.py")
            if p.name not in ("report.py", "cli.py", "inbox.py")
        ),
        *(
            ROOT / k
            for k in (
                "experiment.json",
                "conversions.json",
                "features.py",
                "ledger.py",
                "reconcile.py",
                "growth/goals.py",
                "growth/risk.py",
                "growth/intraday.py",
                "growth/exits.py",
                "universe.py",
                "surprise/study.py",
                "surprise/events.py",
                "surprise/evaluate.py",
                "disclosures/infer.py",
            )
        ),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def validate(result):
    checked(
        result["trading_allowed"] is False
        and result["goal"] == GOAL
        and result["design"] == plan(),
        "目标或研究配置不符",
    )
    checked(
        result["snapshot"] == sha(record_path()) == load(LOCK)["source"], "源快照不符"
    )
    for s in SCOPES:
        section = result["groups"][s]
        seen = {x["key"]: x for x in section["events"]}
        stats = section["events_summary"]
        checked(len(seen) == stats["n"] == plan()["sources"][s], "题号或统计总数不符")
        for k in ("1", "2"):
            accounts = section["accounts"][k]
            for arm in ARMS:
                book = accounts[arm]
                tickets = book["trades"]
                summary = book["summary"]
                checked(
                    {x["key"] for x in tickets}
                    == {key for key, r in seen.items() if arm in r["arms"]}
                    and len(tickets)
                    == summary["eligible"]
                    == stats["horizons"]["20"][arm]["eligible"],
                    "公告未全部纳入模拟",
                )
                checked(
                    summary["filled"] + sum(summary["skipped"].values()) == len(tickets)
                    and summary["audit"]["max_difference_fen"] == 0,
                    "账本不平",
                )
                checked(
                    summary["windows"] == len(book["windows"])
                    and all(
                        w["hit"] == (w["doubled"] and w["within"])
                        for w in book["windows"]
                    ),
                    "翻倍判断不符",
                )
                checked(
                    [z["date"] for z in book["nav"]] == result["dates"][1:]
                    and book["nav"][-1]["equity"] == summary["end_fen"],
                    "净值日期或末值不符",
                )
                for record in [summary, *book["windows"]]:
                    if record["active"]:
                        checked(
                            record["drawdown"] <= record["open_dd"] + 1e-12
                            and record["open_dd"] <= record["upper_dd"] + 1e-12,
                            "风险核验区间异常",
                        )
    for period in result["intraday"].values():
        for path, expected in period["inputs"].items():
            dest = (ROOT / path).resolve()
            checked(
                dest.is_relative_to(ROOT / "data/quality") and sha(dest) == expected,
                "分钟凭证有变化",
            )
    return result


def annotate(scope, rows):
    # An independent, post-hoc source review. It cannot change the selection or any trade.
    evidence = load(HOME / "evidence_notes.json")[scope]
    masking = load(HOME / "mask_notes.json")[scope]
    checked(set(evidence) | set(masking) <= {x["alias"] for x in rows}, "复核题号错位")
    for x in rows:
        x["evidence_note"] = evidence.get(x["alias"])
        x["mask_note"] = masking.get(x["alias"])
    certain = [
        x
        for x in rows
        if not x["evidence_note"] and not x["mask_note"] and not x["audit"]
    ]
    return {
        "evidence": len(evidence),
        "masking": len(masking),
        "strong_notes": sum(
            bool(x["evidence_note"]) and x["strength"] == "H" for x in rows
        ),
        "flagged": len(rows) - len(certain),
        "excluded": table(certain, 20),
        "references": sum(len(x["cited"]) for x in rows),
    }


def calculate():
    selected = before_returns()
    m = history()
    data = {
        "design": plan(),
        "goal": GOAL,
        "trading_allowed": False,
        "snapshot": sha(record_path()),
        "as_of": load(record_path())["as_of"],
        "protocol_time": load(LOCK)["time"],
        "ratings_time": load(SEAL)["time"],
        "dates": m.days[m.begin - 1 :],
        "groups": {
            s: {
                "accounts": {"1": {}, "2": {}},
                "random": {},
                "reads": load(READS / f"{s}.json"),
            }
            for s in SCOPES
        },
    }
    # Pass only review-time records, never joined outcomes or annual figures.
    for scope, a, k, run in runs(m, selected):
        data["groups"][scope]["accounts"][k][a] = run
    data["intraday"] = sensitivity(
        m, data["groups"]["statistical"]["accounts"]["1"]["A"]
    )
    observations = with_outcomes(m, selected)
    for s, events in observations.items():
        block = data["groups"][s]
        block.update(
            events=events,
            events_summary=analyze(events),
            check=annotate(s, events),
            continuity=persistence(events),
        )
        for pair in COMPARISONS:
            observed = block["accounts"]["1"][pair[0]]["summary"]
            stats, values = control(m, selected[s], pair, observed)
            block["random"][pair] = {"summary": stats, "draws": values}
    a, b = ({x["id"]: x for x in observations[s]} for s in SCOPES)
    data["overlap"] = [
        {
            "id": i,
            "name": a[i]["name"],
            "analyst": a[i]["strength"],
            "statistical": b[i]["strength"],
        }
        for i in sorted(a.keys() & b.keys())
    ]
    data["unique"] = len(a.keys() | b.keys())
    return validate(data)


def encoded(value):
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )


def replay(verify=False):
    if not verify:
        freeze_source()
    hashes = sources()
    checked(
        sha(SAVED_RECORD) == load(LOCK)["source"]
        and sha(SAVED_DB) == load(SAVED_RECORD)["db_sha256"],
        "历史快照校验失败",
    )
    result = calculate()
    checked(sources() == hashes, "计算中研究代码或题目发生变化")
    body = encoded(result)
    record = {
        "inputs": hashes,
        "source": result["snapshot"],
        "result": digest(body.encode()),
    }
    if verify:
        checked(
            load(CHECKS) == record and sha(RESULT) == record["result"],
            "复算结果与归档不符",
        )
    else:
        atomic(RESULT, body)
        atomic(CHECKS, encoded(record))
    return result


def read():
    rec = load(CHECKS)
    checked(
        sources() == rec["inputs"] and sha(RESULT) == rec["result"],
        "代码或结果有变化，请先重新验证",
    )
    return validate(load(RESULT))


def status(data):
    print("公告经营质量 · 历史回放 · 截至", data["design"]["end"], "· 未连接券商")
    if record_path() != RECORD:
        print("已使用独立归档，当前公告库与本次试验版本不同")
    check = data["intraday"]["one"]
    if check["verified"] and check["first_seen"]:
        print(
            f"补充核查 · 统计预期 A 组标准成本账户在 {check['date']} {check['low_time']} 回撤至少 {check['lower']:.2%}，突破 25% 门槛。下表为收盘回撤。"
        )
    for s in SCOPES:
        g = data["groups"][s]
        print(SCOPES[s], g["reads"]["channel"])
        for arm, title in ARMS.items():
            st = g["events_summary"]["horizons"]["20"][arm]
            r = g["accounts"]["1"][arm]["summary"]
            info = (
                (
                    f"20 日超额 {st['mean']:+.2%} · 净年化 {r['cagr']:+.2%} · 最大回撤 {r['drawdown']:.2%}"
                    f" · 两年达标 {r['hits']}/{r['windows']}"
                )
                if st["n"] and r["active"]
                else "无可评估结果"
            )
            print(f"  {arm} {title} · {st['n']}/{st['eligible']} 份 · {info}")
