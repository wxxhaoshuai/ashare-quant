"""Controlled experiments with identical accounting, fill clock and exposure limits."""

from collections import Counter, defaultdict
from datetime import datetime

from growth import peaks, risk
from growth.audit import validate_book
from growth.design import design, load
from growth.goals import calendar_trials
from growth.inputs import market
from growth.model import read_scores
from growth.study import INDEX, completed
from growth.trade import prepare, simulate
from ingest import ROOT, SHANGHAI, sha, write_json
from reconcile import checked
from regime.portfolio import check_reference, summarize
from rotation import HERE, OUT, PLAN
from rotation.factors import weeks

REG = OUT / "registration.json"
DATA = OUT / "result.json"
DONE = OUT / "completed.json"


def inputs():
    paths = [
        PLAN,
        INDEX,
        ROOT / "regime/portfolio.py",
        *(HERE / f for f in ("__init__.py", "factors.py", "study.py")),
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def register():
    files = inputs()
    if not REG.exists():
        checked(not DONE.exists(), "missing original registration")
        write_json(
            REG,
            {"files": files, "design": load(PLAN), "recorded": datetime.now(SHANGHAI).isoformat()},
        )
    checked(
        load(REG)["files"] == files and load(REG)["design"] == load(PLAN),
        "different rotation design",
    )
    return sha(REG)


def record_weekly(m, book, series):
    by_date = {v["date"]: v for v in book["nav"]}
    schedules = {w["date"]: w for w in book["schedule"]}
    groups = defaultdict(Counter)
    for h in book["holdings"]:
        if h["date"] in schedules:
            # Attribute with signal-day labels, never a later reclassification.
            vintage = schedules[h["date"]]["signal"]
            name = m.industry(vintage).get(h["code"]) or "未分类"
            groups[h["date"]][name] += h["value"]
    out = []
    for w in series:
        d = w["execute"]
        nav = by_date[d]
        pick = schedules[d]
        active = groups[d]
        checked(
            sum(active.values()) == nav["market"] and w["signal"] == pick["signal"],
            "industry allocation mismatch",
        )
        leaders = sum(active[r["name"]] for r in w["rows"] if r["rank"] <= 3)
        out.append(
            {
                "day": d,
                "nav": nav["equity"],
                "market": nav["market"],
                "target": pick["exposure"],
                "leaders": leaders,
                "amounts": dict(active),
            }
        )
    return out


def campaign(m, z, plan, arm, scenario, mode, history, ref):
    prepared = prepare(m, z, arm)
    full, trials = calendar_trials(m.days, plan)
    rows = []
    proof = Counter()
    for i, t in enumerate([full, *trials]):
        book = simulate(m, prepared, plan, arm, scenario, t, goal_exit=bool(i))
        target = plan["capital_cny"] * 100 * plan["goal"]["multiple"]
        exit_day = next(
            (w["date"] for w in book["schedule"] if i and w["prior_equity"] >= target), None
        )
        audit, info = validate_book(m, plan, t, arm, book, scenario, exit_on=exit_day)
        marks = risk.one_book(m, plan, info, book)
        proof.update({k: audit[k] for k in ("days", "orders", "max_difference_fen")})
        end = book["nav"][-1]
        row = {
            **info,
            "risk": marks,
            "exit_day": exit_day,
            "qualified": bool(info.get("doubled") and marks["within"]),
            "conservative": bool(info.get("doubled") and marks["upper_within"]),
            "cash_goal": bool(
                exit_day and end["cash"] >= target and not end["market"] and marks["within"]
            ),
        }
        if mode == "original":
            check_reference(row, ref, arm["id"], scenario, i)
        if i == 0:
            weekly = record_weekly(m, book, history)
            path = [row["start_fen"], *(r["equity"] for r in book["nav"])]
        rows.append(row)
    main = rows.pop(0)
    return {
        "full": main,
        "weekly": weekly,
        "path": path,
        "trials": rows,
        "summary": summarize(rows),
        "proof": {**proof, "accounts": 1 + len(rows)},
    }


def calculate(folder, reference):
    spec = load(PLAN)
    plan = design()
    arms = {a["id"]: a for a in peaks.arms(plan)}
    m = market()
    z = read_scores(m, folder)
    history, adjusted = weeks(m, z, spec)
    print(
        len(history),
        "个调仓周，合计",
        sum(len(w["rows"]) for w in history),
        "个有效行业观察",
        flush=True,
    )
    checked(
        spec["scenarios"] == plan["scenarios"]
        and list(z.columns) == list(adjusted.columns)
        and z.drop(columns=["leader", "price"]).equals(adjusted.drop(columns=["leader", "price"])),
        "nonranking data changed",
    )
    result = {}
    for key in spec["arms"]:
        result[key] = {}
        for sc in spec["scenarios"]:
            result[key][sc] = {}
            for mode in spec["modes"]:
                scores = z if mode == "original" else adjusted
                panel = campaign(m, scores, plan, arms[key], sc, mode, history, reference)
                result[key][sc][mode] = panel
                print(key, sc, mode, panel["proof"]["accounts"], "个账户逐笔核对完成", flush=True)
    anchor = calendar_trials(m.days, plan)[0].anchor
    benchmark = m.index.loc[anchor:, "H00300"]
    return {
        "id": spec["id"],
        "simulation_only": True,
        "history": history,
        "dates": benchmark.index.tolist(),
        "benchmark": [round(i * 100) for i in benchmark],
        "result": result,
    }


def read():
    done = load(DONE)
    checked(
        done["registration"] == sha(REG)
        and load(REG)["files"] == inputs()
        and load(REG)["design"] == load(PLAN)
        and sha(DATA) == done["data"],
        "stale rotation study",
    )
    return load(DATA)


def run(replay=False):
    folder, reference, _ = completed()
    if DONE.is_file() and not replay:
        return read()
    checked(not replay or DONE.is_file(), "no registered results")
    stamp = register()
    result = calculate(folder, reference)
    checked(register() == stamp, "source changed while running")
    if replay:
        checked(result == read(), "replay mismatch")
        print("重新模拟一致")
    else:
        write_json(DATA, result)
        write_json(
            DONE,
            {
                "registration": stamp,
                "data": sha(DATA),
                "completed": datetime.now(SHANGHAI).isoformat(),
            },
        )
    return read()
