"""Regime-aware research. A read-only client of earlier data, with no execution endpoint."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAN = HERE / "plan.json"
HOME = ROOT / "artifacts/adapt/v1.1"
DESIGN = HOME / "design.json"
PANEL = HOME / "inputs"
BOOKS = HOME / "ledgers"
CHECK = HOME / "assessment"
REPORTS = ROOT / "reports"
EXPERTS = ("price", "combined", "leader", "defensive")
SAMPLES = ("dev", "recent")
MODES = ("standard", "double", "prefunded")
LOOP = ("mix", "scale", "route", "conditional", "smart")
ARMS = {
    "price": "原 AI 量价",
    "combined": "原 AI 多因子",
    "leader": "固定强势",
    "defensive": "固定低波",
    "equal": "四种等权",
    "flat": "等权 · 八成上限",
    "mix": "只换风格",
    "scale": "只调仓位",
    "route": "换风格并调仓",
    "pool": "学习 · 不分行情",
    "conditional": "学习 · 区分行情",
    "smart": "分行情学习并调仓",
}
STATES = {
    "rise": "偏强",
    "mixed": "震荡",
    "repair": "修复",
    "fall": "偏弱",
    "stress": "压力",
}
PRIMARY = "route"
CAPITAL = 100_000_000
KEYS = ["signal", "code"]
