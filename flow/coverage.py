"""Auditable reasons for excluded stocks and for restricting the use of current financials."""

import numpy as np
import pandas as pd

from flow.fundamentals import FIELDS, fundamentals
from growth.collect import checked_file
from ingest import RAW
from reconcile import checked


def available_history(z):
    financial = fundamentals(z)
    ready = (
        financial[["profit_delta", "margin_delta", "revenue_growth"]]
        .notna()
        .all(axis=1)
    )
    checked(
        financial.loc[ready, "fin_known"].lt(z.loc[ready, "signal"]).all()
        and np.isfinite(financial.loc[ready, list(FIELDS)]).all().all(),
        "正式财报可见性异常",
    )
    period = z.execute.str[:4].where(z["sample"].ne("snapshot"), "末周观察")
    work = pd.DataFrame(
        {
            "时期": period,
            "信号": z.signal,
            "代码": z.code,
            "可比": ready,
            "最晚可用日": financial.fin_known.where(ready, ""),
        }
    )
    weekly = (
        work.groupby(["时期", "信号"], sort=False)
        .agg(
            合格股票数=("代码", "size"),
            同比数据齐全=("可比", "sum"),
            最晚可用日=("最晚可用日", "max"),
        )
        .reset_index()
    )
    weekly["覆盖率"] = weekly["同比数据齐全"] / weekly["合格股票数"]
    periods = []
    for year, rows in work.groupby("时期", sort=False):
        periods.append(
            {
                "period": year,
                "n": len(rows),
                "valid": int(rows["可比"].sum()),
                "firms": int(rows.loc[rows["可比"], "代码"].nunique()),
                "weeks": rows["信号"].nunique(),
            }
        )
    return periods, weekly


def exclusions(m, current):
    names = sorted(m.universe.members(m.last, m.last))
    p = m.panel
    t = p.t[m.last]
    eligible = p.eligible(t, names, m.cfg)
    codes = set(p.codes[eligible])
    checked(
        codes == set(current.code) and len(names) == 300 and set(names) >= codes,
        "与当周成分股不符",
    )
    names_by_code = (
        pd.read_parquet(checked_file(RAW / "basic.parquet")).set_index("code").code_name
    )
    omitted = []
    for code in sorted(set(names) - codes):
        j = p.j[code]
        active = int(p.active[t - 59 : t + 1, j].sum())
        nominals = int((p.c[t - m.cfg["min_history"] : t + 1, j] > 0).sum())
        causes = []
        if not p.active[t, j]:
            causes.append("信号日未交易")
        if p.st[t, j]:
            causes.append("风险警示")
        if not p.adv[t, j] >= m.cfg["min_daily_amount_20"]:
            causes.append("近20日日均成交额不足")
        if active < m.cfg["min_active_60"]:
            causes.append(f"近60日交易{active}天，少于{m.cfg['min_active_60']}天")
        if nominals < m.cfg["min_history"] + 1:
            causes.append("历史价格不足")
        checked(causes, "排除原因未记录")
        omitted.append(
            {
                "name": names_by_code.loc[code],
                "code": code,
                "reasons": "，".join(causes),
            }
        )
    return omitted


def membership_note(current):
    """Read the dated notice, never the later daily feed. Never rescore the old selection."""
    from freshness import plan

    event, before, after = plan()
    day = current.signal.iloc[0]
    checked(
        current.signal.eq(day).all()
        and set(current.code).issubset(before)
        and event.known <= day < event.effective
        and set(event.removed) == before - after
        and set(event.added) == after - before,
        "调样日期或原始股票池与末周不一致",
    )
    named = pd.read_parquet(checked_file(RAW / "basic.parquet")).set_index("code")
    changes = []
    ranks = current.set_index("code").code_rank.to_dict()
    for code in sorted(before ^ after):
        changes.append(
            {
                "公告日": event.known,
                "调样日": event.effective,
                "方向": "调入" if code in after else "调出",
                "代码": code,
                "简称": named.at[code, "code_name"],
                "原评分日": day,
                "原综合名次": ranks.get(code),
            }
        )
    table = pd.DataFrame(changes)
    table["原综合名次"] = table["原综合名次"].astype("Int64")
    gone = current.code.isin(event.removed)
    info = {
        "known": event.known,
        "effective": event.effective,
        "notice": event.source,
        "in": len(event.added),
        "out": len(event.removed),
        "leaving": int(gone.sum()),
        "overlap": int((gone & current.both).sum()),
        "top20": int((gone & current.code_rank.le(20)).sum()),
        "new": [
            {"code": r["代码"], "name": r["简称"]}
            for r in changes
            if r["方向"] == "调入"
        ],
    }
    return info, table, gone
