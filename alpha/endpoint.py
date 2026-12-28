"""Use the frozen ledger's directional price and ST rules for gross research labels."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from alpha import OUT, ROOT
from alpha.common import guard, read, sha, write
from ledger import price_limits

REVISION = OUT / "label_review.json"
PRELIMINARY = OUT / "search_receipt.json"
CONVENTION = "alpha-open-direction-1"


def reason(code, day, opening, previous, st, buy):
    if not (
        np.isfinite(opening)
        and np.isfinite(previous)
        and opening > 0
        and previous > 0
        and np.isfinite(st)
    ):
        return "no_open"
    lower, upper = price_limits(code, day, int(previous), bool(st))
    if not lower <= opening <= upper:
        return "special_price_rule"
    if buy and st:
        return "risk_warning"
    if buy and opening >= upper:
        return "limit_up"
    if not buy and opening <= lower:
        return "limit_down"
    return ""


def rejected(p, t, j, buy):
    quotes = zip(
        p.codes[j],
        np.asarray(p.days)[t],
        p.o[t, j],
        p.prev[t, j],
        p.st[t, j],
        strict=True,
    )
    return np.array([reason(*values, buy) for values in quotes], dtype=object)


def rationale(create=False):
    snapshot = read(PRELIMINARY)
    guard(
        snapshot["file"] == sha(OUT / "search.json")
        and snapshot["crosscheck"] == sha(OUT / "search_check.json")
        and snapshot["protocol"] == sha(OUT / "protocol.json"),
        "原始搜索档案变化",
    )
    values = {
        "id": CONVENTION,
        "protocol": snapshot["protocol"],
        "first_search": sha(PRELIMINARY),
        "ledger": sha(ROOT / "ledger.py"),
        "decision": "原开盘观察仅核对开盘交易状态，未按方向剔除涨跌停和风险警示。保留第一次搜索和逐周记录供追溯，停止用于排序。未读取正式验证收益汇总。固定使用与账本一致的方向性限制后，只重做原预算的一轮搜索。不得根据验证结果在两轮间选择。",
        "labels": "两个开盘必须有成交记录。入场剔除风险警示和涨停买入，离场剔除跌停卖出，两端均剔除超出普通价格范围的情况。上游原始标签仅用于对账。整手、资金、滑点及实际成交由账户检验。",
        "pool": "前组相对全池由整周有合格收益端点的所有候选计算，因子缺失不缩小基准池。按因子值划分组别后才剔除无结果者，记录有效组差周数。",
    }
    if create and not REVISION.exists():
        write(
            REVISION,
            dict(
                values,
                locked=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(
                    timespec="seconds"
                ),
            ),
            sealed=True,
        )
    prior = read(REVISION)
    guard(prior == dict(values, locked=prior["locked"]), "方向限制复核说明不符")
    return prior
