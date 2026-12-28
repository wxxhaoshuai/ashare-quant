"""Forward-only local A-share simulation. No brokerage configuration or order gateway."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "data" / "forward"
ARCHIVE = ROOT / "artifacts" / "forward"
REPORT = ROOT / "reports"
BENCH = "sh.000300"
