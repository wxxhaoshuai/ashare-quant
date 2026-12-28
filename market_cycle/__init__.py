"""Read-only market cycle report. This module never controls the paper broker."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/market_cycle"
OUT = ROOT / "reports"
CODES = {
    "000300": "沪深300",
    "000985": "中证全指",
    "000905": "中证500",
    "000852": "中证1000",
}
FIRST = "2024-01-02"
