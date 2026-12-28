"""One follow-up: include already observed opening highs in the prior cushion policy."""

from datetime import datetime

from growth import HERE, OUT, cushion
from growth.design import design, load
from ingest import SHANGHAI, sha, write_json
from reconcile import checked

DETAIL = HERE / "peaks.json"
RECEIPT = OUT / "peaks-registration.json"


def arms(plan, *, record=False):
    spec = load(DETAIL)
    baseline = cushion.arms(plan)
    checked([a["id"] for a in baseline] == spec["bases"], "different peak controls")
    data = dict(
        reference=sha(cushion.RECEIPT),
        exits=sha(OUT / "exit-registration.json"),
        plan=spec,
        definition=sha(DETAIL),
        source=sha(HERE / "peaks.py"),
    )
    if record:
        if RECEIPT.exists():
            raise FileExistsError("peak treatment already registered")
        write_json(RECEIPT, dict(created=datetime.now(SHANGHAI).isoformat(timespec="seconds"), **data))
    r = load(RECEIPT)
    checked(r == {"created": r["created"], **data}, "peak policy changed")
    return [
        dict(
            a,
            id=a["id"].replace("cushion_", "peaks_"),
            risk="peaks",
            name=a["name"].replace("回撤减仓", "开收盘减仓"),
        )
        for a in baseline
    ]


def before_trading(account, panel, t):
    """Opening entitlement and conversions have posted. Existing orders are already frozen."""
    value = account.cash + sum(account.pending.values())
    for c, n in account.holdings.items():
        price = int(panel.o[t, panel.j[c]])
        checked(price > 0 and n > 0, f"missing open for held security {c} {panel.days[t]}")
        value += n * price
    return value


if __name__ == "__main__":
    print([a["id"] for a in arms(design(), record=True)], sha(RECEIPT))
