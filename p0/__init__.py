"""Stage 8, second round. Research artifacts only. Never import a broker or start a service."""

from pathlib import Path

from alpha import OUT as ORIGINAL
from alpha import ROOT

HERE = Path(__file__).resolve().parent
HOME = ROOT / "artifacts/p0/v2.1"
PLAN = HERE / "plan.json"
R1 = ORIGINAL / "r1"
BASE = ORIGINAL / "observation"
ARCHIVE = HOME / "r2"
PROTOCOL = HOME / "protocol.json"
WATCH = HOME / "observation"
REPORTS = ROOT / "reports"
DATES = ("validation", "recent")
