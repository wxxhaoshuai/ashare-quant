"""Retrospective earnings quality study. No broker, credentials or service calls."""

from pathlib import Path

from growth.design import load
from ingest import ROOT

HOME = Path(__file__).resolve().parent
READS = HOME / "reads"
OUT = ROOT / "artifacts" / "quality"
REPORTS = ROOT / "reports"
PLAN = HOME / "design.json"
LOCK = HOME / "locked.json"
SCOPES = {"analyst": "机构预期", "statistical": "统计预期"}
DRIVERS = {
    "V": "销量与订单",
    "P": "产品与渠道",
    "E": "效率与成本",
    "C": "周期与价格",
    "F": "税费、投资等",
    "R": "恢复或低基数",
    "U": "驱动不明",
}
STRENGTH = {
    "H": "经营证据较强",
    "M": "混合或证据弱",
    "L": "缺少经营支持",
    "U": "无法判断",
}
RISKS = {
    "D": "需求与订单兑现",
    "C": "售价或原料价格波动",
    "E": "产能与成本执行",
    "F": "非主营贡献消退",
    "R": "基数与恢复效应消退",
    "U": "披露不足",
}
ARMS = {
    "A": "仅超预期",
    "B": "叠加 AI",
    "C": "AI ＋ 市场和行业",
    "D": "仅叠加市场和行业",
}


def plan():
    return load(PLAN)
