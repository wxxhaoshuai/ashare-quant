"""Matched turnover controls for new P0 hypotheses. No access to a trading service."""

from pathlib import Path

from p0 import ROOT

HERE = Path(__file__).resolve().parent
PLAN = HERE / "plan.json"
HOME = ROOT / "artifacts/p0lab/r3"
PROTOCOL = HOME / "design.json"
PANEL = HOME / "inputs"
BOOKS = HOME / "evaluation"
DATES = ("validation", "recent")
KEYS = ["signal", "code"]
MODES = ("standard", "double", "prefunded")
BASE = "price"
SLOW = "avg4"
