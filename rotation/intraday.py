"""Tighten a daily high-low envelope on 2021-02-18 only. Never feeds into stock selection."""

import signal
from pathlib import Path

import pandas as pd

from growth import minutes, peaks
from growth.collect import checked_file
from growth.design import design, load
from growth.goals import calendar_trials
from growth.inputs import market
from growth.model import read_scores
from growth.study import completed
from growth.trade import prepare, simulate
from ingest import DATA, bs, checkpoint, connect, request, sha, write_json
from reconcile import checked
from rotation import OUT, PLAN
from rotation.factors import weeks
from rotation.study import DATA as STUDY
from rotation.study import read

DAY = minutes.DAY
EXTRA = ("sh.600031", "sh.600989", "sz.000333")
STORE = DATA / "rotation" / "minutes" / DAY
DEST = OUT / "bounds.json"


def fetch():
    connect()
    try:
        for code in EXTRA:
            path = STORE / f"{code}.parquet"
            checkpoint(
                path,
                lambda code=code: request(
                    bs.query_history_k_data_plus,
                    code,
                    minutes.COLS,
                    DAY,
                    DAY,
                    frequency="5",
                    adjustflag="3",
                ),
            )
            print(code, len(pd.read_parquet(checked_file(path))), flush=True)
    finally:
        signal.alarm(15)
        bs.logout()
        signal.alarm(0)


def tape():
    data, records = minutes.review()
    base = pd.read_parquet(
        DATA / "dev/bars.parquet", filters=[("date", "=", DAY)]
    ).set_index("code")
    for code in EXTRA:
        path = checked_file(STORE / f"{code}.parquet")
        frame = pd.read_parquet(path)
        d = minutes.prices(frame, code, base.loc[code])
        data[code] = d
        records[code] = {
            "sha256": sha(path),
            "rows": len(frame),
            "volume_delta": d["volume_delta"],
        }
    return data, records


def check(study):
    if not DEST.is_file():
        return None
    rec = load(DEST)
    _, sources = tape()
    checked(
        rec["day"] == DAY
        and rec["sources"] == sources
        and rec["study"] == sha(STUDY)
        and rec["source"] == sha(Path(__file__))
        and set(rec["results"]) == {"standard", "double"},
        "intraday review inputs changed",
    )
    for scenario, result in rec["results"].items():
        risks = study["result"][minutes.KEY][scenario]["rotation"]["full"]["risk"]
        checked(
            result["prior_lower"] == risks["drawdown"]
            and result["prior_upper"] == risks["upper"]
            and risks["drawdown"]
            <= result["lower"]
            <= result["upper"]
            <= risks["upper"]
            and result["candidate_peak_dates"] == [DAY]
            and len(result["rows"]["close"]) == 48
            and result["code_count"] == 10,
            "intraday inconsistency",
        )
    return rec


def run(verify=False):
    study = read()
    m = market()
    plan = design()
    arm = next(a for a in peaks.arms(plan) if a["id"] == minutes.KEY)
    z = read_scores(m, completed()[0])
    history, adjusted = weeks(m, z, load(PLAN))
    checked(history == study["history"], "incorrect rotation decisions")
    prepared = prepare(m, adjusted, arm)
    prices, sources = tape()
    results = {}
    for sc in ("standard", "double"):
        trial = calendar_trials(m.days, plan)[0]
        book = simulate(m, prepared, plan, arm, sc, trial, goal_exit=False)
        original = study["result"][minutes.KEY][sc]["rotation"]
        full = original["full"]
        checked(
            original["path"][1:] == [x["equity"] for x in book["nav"]],
            "continuous NAV mismatch",
        )
        codes = sorted(h["code"] for h in book["holdings"] if h["date"] == DAY)
        checked(
            set(codes) - set(minutes.CODES) == set(EXTRA), "unexpected new positions"
        )
        result = minutes.refine(book, m.panel, prices, full["risk"], full["start_fen"])
        results[sc] = {**result, "codes": codes}
        print(sc, result["prior_upper"], "→", result["upper"], result["result"])
    record = {
        "study": sha(STUDY),
        "source": sha(Path(__file__)),
        "day": DAY,
        "sources": sources,
        "results": results,
    }
    if verify:
        checked(record == check(study), "five-minute replay differs")
    else:
        write_json(DEST, record)
        check(study)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "run", "verify"))
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    else:
        run(args.action == "verify")
