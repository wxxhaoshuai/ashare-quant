"""Descriptive repeat checks using the exact historical signal calendar. No forward returns."""

import pandas as pd

from reconcile import checked

FIELDS = {
    "weeks_known": "最近13个信号周可核对周数",
    "weeks_both": "最近13个信号周两项偏强且复算通过周数",
    "run_weeks": "截至当周连续符合周数_最多13",
    "prior_signal": "前次不重叠信号日",
    "prior_result": "前次不重叠复核",
    "prior_share": "前次不重叠融资占比_小数",
}
WINDOW = 13


def continuity(panel):
    """Don't roll across missing names, and exclude even cross-kind day overlaps."""
    fields = ["signal", "t", "code", "label", "financing", "sensitivity", "buy_share"]
    z = panel[fields].copy()
    clock = z[["t", "signal"]].drop_duplicates().sort_values("t")
    checked(
        len(clock) >= WINDOW
        and not z.duplicated(["t", "code"]).any()
        and clock.t.is_unique
        and clock.signal.is_unique
        and clock.signal.is_monotonic_increasing
        and z[["label", "financing", "sensitivity"]].isin([-1, 0, 1, 2]).all().all(),
        "两次观察的交易时钟或方向有误",
    )
    now = clock.t.iloc[-1]
    # For t, prices cover [t-19, t], buys [t-20, t-1]. Make the unions disjoint.
    old = clock[clock.t < now - 20]
    checked(len(old) > 0, "缺少与本期完全不重叠的对照")
    previous = old.t.iloc[-1]
    past = old.signal.iloc[-1]
    recent = clock.tail(WINDOW).t.tolist()
    codes = z.loc[z.t == now, "code"].tolist()
    columns = list(dict.fromkeys([previous, *recent]))
    sample = z[z.t.isin(columns) & z.code.isin(codes)].copy()
    tri = sample[["label", "financing", "sensitivity"]]
    sample["result"] = tri.eq(1).all(axis=1).astype("Int8").where(tri.ne(2).all(axis=1))
    grid = sample.pivot(index="code", columns="t", values="result").reindex(
        index=codes, columns=columns
    )
    values = grid[recent]
    last = grid[previous]
    ratio = sample[sample.t == previous].set_index("code").buy_share
    streak = values.iloc[:, ::-1].fillna(0).astype("int64").cumprod(axis=1).sum(axis=1)
    result = pd.DataFrame(
        {
            "weeks_known": values.count(axis=1),
            "weeks_both": values.fillna(0).astype("int64").sum(axis=1),
            "run_weeks": streak.astype("Int64").where(values[now].notna()),
            "prior_signal": past,
            "prior_result": last.map({1: "符合", 0: "未满足"}).fillna("资料不足"),
            "prior_share": ratio.reindex(codes),
        }
    )
    result.index.name = "code"
    checked(
        result.index.tolist() == codes
        and result.weeks_both.le(result.weeks_known).all()
        and (result.run_weeks.fillna(0) <= result.weeks_both).all(),
        "持续性记录与末周股票错位",
    )
    return result
