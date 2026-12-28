"""Post-hoc high-water-mark exposure diagnostic, isolated from the original nine methods."""

from datetime import datetime
from fractions import Fraction

from growth import HERE, OUT
from growth.design import RECORD, design, load
from ingest import SHANGHAI, sha, write_json
from reconcile import checked

DETAIL = HERE / "cushion.json"
RECEIPT = OUT / "cushion-registration.json"


def limit(equity, peak, maximum, drawdown):
    """Evaluate the floor comparison in integer fen. A target is not an executable stop."""
    checked(0 < equity <= peak and 0 < maximum <= 1 and 0 < drawdown < 1, "invalid exposure state")
    d = Fraction(str(drawdown))
    available = equity * d.denominator - peak * (d.denominator - d.numerator)
    return min(maximum, max(0, available) / (d.numerator * equity))


def arms(plan, *, record=False):
    cfg = load(DETAIL)
    registered = [arm for arm in plan["strategies"] if arm["risk"] == "full"]
    checked(
        [arm["id"] for arm in registered] == cfg["bases"] == ["price", "rich", "leader"]
        and cfg["scenarios"] == plan["scenarios"]
        and plan["exposure"]["max"] == 0.98
        and plan["goal"]["max_drawdown"] == 0.25,
        "cushion study disagrees with original control set",
    )
    record_data = dict(
        plan=cfg, original=sha(RECORD), policy=sha(DETAIL), module=sha(HERE / "cushion.py")
    )
    if record:
        if RECEIPT.exists():
            raise FileExistsError("cushion study already registered")
        write_json(
            RECEIPT, dict(created=datetime.now(SHANGHAI).isoformat(timespec="seconds"), **record_data)
        )
    locked = load(RECEIPT)
    checked(locked == {"created": locked["created"], **record_data}, "cushion diagnostic changed")
    return [
        dict(a, id="cushion_" + a["id"], risk="cushion", name=a["name"] + " · 回撤减仓")
        for a in registered
    ]


if __name__ == "__main__":
    print([a["id"] for a in arms(design(), record=True)], sha(RECEIPT))
