"""Research-only Alpha lab. No orders, broker configuration, or forward account writes."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "alpha"
DATA = ROOT / "data" / "alpha"
OUT = ROOT / "artifacts" / "alpha"
REPORT = ROOT / "reports"
PLAN = HERE / "plan.json"
OLD = ROOT / "artifacts" / "flow"
