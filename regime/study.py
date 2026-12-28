"""Frozen comparison, strictly separate from the most recent observation."""

from datetime import datetime
from importlib.metadata import version

from growth.design import design, load
from growth.inputs import market
from growth.model import read_scores
from growth.study import INDEX, completed
from ingest import ROOT, SHANGHAI, sha, write_json
from reconcile import checked
from regime import HERE, OUT, RULES, portfolio, probe, state

RECORD = OUT / "registration.json"
DATA = OUT / "result.json"
INDEX_FILE = OUT / "completed.json"


def identity():
    inputs = [
        RULES,
        INDEX,
        *(HERE / f for f in ("__init__.py", "study.py", "state.py", "portfolio.py", "probe.py")),
    ]
    return dict(
        version=load(RULES)["version"],
        files={str(p.relative_to(ROOT)): sha(p) for p in inputs},
        sklearn=version("scikit-learn"),
    )


def register():
    ident = identity()
    if not RECORD.exists():
        write_json(
            RECORD,
            dict(
                design=ident,
                spec=load(RULES),
                created=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            ),
        )
    checked(
        load(RECORD)["design"] == ident and load(RECORD)["spec"] == load(RULES),
        "regime design changed, use a separate experiment",
    )
    return sha(RECORD)


def calculate(folder, ref):
    plan, spec = design(), load(RULES)
    m = market()
    z = read_scores(m, folder)
    rows = state.history(m, spec)
    # Never pass labels or fitted probabilities into the portfolio engine.
    estimates = probe.estimates(rows, m.index["000300"], spec["probe"])
    panels = portfolio.experiments(m, z, plan, spec, rows, ref)
    anchor = panels[spec["arms"][0]]["standard"]["off"]["full"]["anchor"]
    bench = m.index.loc[anchor:, "H00300"]
    return dict(
        version=spec["version"],
        weeks=rows,
        diagnostic=estimates,
        scores=probe.scores(estimates),
        result=panels,
        dates=bench.index.tolist(),
        benchmark=[round(x * 100) for x in bench],
        simulation_only=True,
    )


def read():
    meta = load(INDEX_FILE)
    checked(
        meta["registered"] == sha(RECORD)
        and load(RECORD)["design"] == identity()
        and meta["data"] == sha(DATA),
        "regime receipt or study changed",
    )
    return load(DATA)


def run(replay=False):
    folder, ref, _ = completed()
    if INDEX_FILE.exists() and not replay:
        return read()
    checked(not replay or INDEX_FILE.exists(), "missing historical study")
    stamp = register()
    study = calculate(folder, ref)
    checked(register() == stamp, "inputs changed while running")
    if replay:
        checked(study == read(), "regime replay differs from stored results")
        print("重新模拟与归档一致")
    else:
        write_json(DATA, study)
        write_json(
            INDEX_FILE,
            dict(
                registered=stamp,
                data=sha(DATA),
                completed=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            ),
        )
    return read()
