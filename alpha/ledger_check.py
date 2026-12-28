"""Rebuild every book's cash-inclusive OHLC equity by SQL from saved rows only.

No imports from the execution, selection, or risk engines. The comparison reuses
the saved quantities and charges, so it tests arithmetic, not actual fillability.
"""

from math import isclose

import duckdb

from alpha import OUT, ROOT
from alpha.common import guard, read, sha, write

HERE = OUT / "r1"
PATH = OUT / "ledger_check.json"
BARS = {
    "validation": ROOT / "data/dev/bars.parquet",
    "recent": ROOT / "data/all/bars.parquet",
}
INITIAL = 100_000_000
SQL = """
with marks as (
    select arm,scenario,trial,h.date,
           count(*) as n, sum(h.shares*b.close) as c, sum(h.shares*b.open) as o,
           sum(h.shares*b.high) as hi, sum(h.shares*b.low) as lo,
           countif(b.code is null or b.close is distinct from h.price or
                   h.shares*b.close is distinct from h.value or h.shares<=0 or
                   not coalesce(b.low>0 and b.low<=b.open and b.high>=b.open
                   and b.low<=b.close and b.high>=b.close,false)) as bad_marks
    from holdings h left join bars b using(date,code) group by all
), deals as (
    select arm,scenario,trial,t.date,count(*) as orders, countif(t.filled<>0) as fills,
           sum(t.filled*coalesce(t.price,0)) as buys,
           sum(t.commission+t.stamp+t.transfer+t.impact) as costs,
           countif(t.signal>=t.date or t.cash<0 or (t.filled<>0 and
                   (b.code is null or b.open is distinct from t.price))) as bad_orders
    from orders t left join bars b using(date,code) group by all
), income as (
    select arm,scenario,trial,date,sum(gross) as gross_div,sum(reserve) as reserved,
           count(*) as payments
    from distributions group by all
), balances as (
    select n.*, coalesce(m.n,0) as marks, coalesce(m.bad_marks,0) as bad_marks,
           coalesce(t.bad_orders,0) as bad_orders,coalesce(t.orders,0) as orders,
           coalesce(t.fills,0) as fills, coalesce(t.costs,0) as costs,
           coalesce(i.gross_div,0) as gross_div, coalesce(i.reserved,0) as reserved,
           coalesce(i.payments,0) as payments,
           100000000 + sum(coalesce(i.gross_div,0)-coalesce(i.reserved,0)
             -coalesce(t.buys,0)-coalesce(t.costs,0)) over history as cash_due,
           cash_due+coalesce(m.c,0) as cls,
           cash_due+coalesce(m.o,0) as op,
           op+coalesce(t.costs,0) as before_cost,
           cash_due+coalesce(m.hi,0) as top,
           cash_due+coalesce(m.lo,0) as bottom
    from nav n
    left join marks m using (arm,scenario,trial,date)
    left join deals t using (arm,scenario,trial,date)
    left join income i using (arm,scenario,trial,date)
    window history as (partition by n.arm,n.scenario,n.trial order by n.date
                       rows between unbounded preceding and current row)
), levels as (
    select *,
        greatest(100000000,max(cls) over incl) as close_peak,
        greatest(100000000,before_cost,max(greatest(cls,before_cost)) over prev) as open_peak,
        greatest(open_peak,cls) as day_peak,
        greatest(100000000,max(greatest(before_cost,top)) over incl) as upper_peak
    from balances
    window prev as (partition by arm,scenario,trial order by date
                    rows between unbounded preceding and 1 preceding),
           incl as (partition by arm,scenario,trial order by date
                    rows between unbounded preceding and current row)
)
select arm,scenario,trial,count(*) as days,count(distinct date) as unique_days,
       min(date) as first_date, max(date) as last_date,
       arg_max(cls,date) as end_fen,sum(costs) as cost_fen,
       sum(gross_div) as gross_dividends,sum(reserved) as dividend_reserve,
       sum(orders) as orders,sum(fills) as fills,sum(payments) as payments,sum(marks) as marks,
       sum(bad_orders+bad_marks)+countif(marks<>positions or cash<0) as bad,
       max(greatest(abs(cash_due-cash-receivable),abs(cls-equity),
           abs(cls-cash_due-market))) as difference,
       max((close_peak-cls)/close_peak) as drawdown,
       max(greatest((open_peak-op)/open_peak,(day_peak-cls)/day_peak)) as open_dd,
       max((upper_peak-bottom)/upper_peak) as upper_dd,
       bool_and(4*op>=3*open_peak and 4*cls>=3*day_peak) as open_within,
       bool_and(4*bottom>=3*upper_peak) as upper_within
from levels group by arm,scenario,trial
"""


def extract(con, folder, sample):
    for name in ("nav", "holdings", "orders", "distributions"):
        mask = str(folder / sample / "*" / "*" / (name + ".parquet"))
        raw = con.read_parquet(mask, filename=True)
        raw.project(
            "*, string_split(filename,'/')[-3] as arm, string_split(filename,'/')[-2] as scenario"
        ).create_view(name, replace=True)
    con.read_parquet(str(BARS[sample])).project(
        "date,code,open,high,low,close"
    ).create_view("bars", replace=True)
    result = con.execute(SQL)
    cols = [x[0] for x in result.description]
    return [dict(zip(cols, r, strict=True), sample=sample) for r in result.fetchall()]


def match(row, saved):
    guard(
        row["bad"] == row["difference"] == 0 and row["days"] == row["unique_days"],
        "出现错价、重复日期或资金差异",
    )
    guard(
        saved["start_fen"] == INITIAL
        and row["end_fen"] - INITIAL == saved["net_fen"]
        and row["first_date"] == saved["first"]
        and row["last_date"] == saved["last"],
        "期初、期末或日期不符",
    )
    for k in (
        "days",
        "end_fen",
        "cost_fen",
        "gross_dividends",
        "dividend_reserve",
        "orders",
        "fills",
        "open_within",
        "upper_within",
    ):
        guard(row[k] == saved[k], "账户字段不符 " + k)
    diff = max(
        abs(row[x] - saved[y])
        for x, y in (
            ("open_dd", "open_dd"),
            ("upper_dd", "upper"),
            ("drawdown", "drawdown"),
        )
    )
    guard(
        diff < 1e-12
        and isclose(
            row["end_fen"] / INITIAL - 1, saved["total"], abs_tol=1e-12, rel_tol=0
        ),
        "回撤或收益率不符",
    )
    if row["trial"] != "full":
        doubled = row["end_fen"] >= 2 * INITIAL
        guard(
            doubled == saved["doubled"]
            and (doubled and row["open_within"]) == saved["qualified"],
            "两年目标判断不符",
        )
    return diff


def compare(folder):
    record = read(folder / "summary.json")
    reference = [*record["accounts"], *record["windows"]]

    def key(r):
        return (r["sample"], r["arm"], r["scenario"], r.get("key", r.get("trial")))

    seen = {key(r): r for r in reference}
    guard(len(seen) == len(reference), "账户标识重复")
    with duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "900MB",
            "preserve_insertion_order": False,
        }
    ) as con:
        results = [r for sample in BARS for r in extract(con, folder, sample)]
    guard(
        len(results) == len(reference) and set(seen) == {key(r) for r in results},
        "SQL 账户范围不同",
    )
    worst = max(match(r, seen[key(r)]) for r in results)
    totals = {
        k: sum(r[k] for r in results)
        for k in ("days", "orders", "payments", "marks", "fills")
    }
    guard(
        all(
            totals[k] == record["audit"][k]
            for k in ("days", "orders", "payments", "marks")
        ),
        "SQL 明细笔数不符",
    )
    return dict(
        totals,
        accounts=len(results),
        max_money_error_fen=max(r["difference"] for r in results),
        max_drawdown_error=worst,
    )


def verify():
    source = read(HERE / "complete.json")
    files = {}
    results = {}
    for name in ("ledgers", "increment_ledgers"):
        folder = HERE / name
        for p in folder.rglob("*"):
            if p.is_file() and (p.suffix == ".parquet" or p.name == "summary.json"):
                key = str(p.relative_to(HERE))
                guard(sha(p) == source["files"][key], "SQL 核对输入发生变化")
                files[key] = source["files"][key]
        results[name] = compare(folder)
    guard(
        len(files)
        == sum(
            k.split("/", 1)[0] in results and k.endswith((".parquet", "/summary.json"))
            for k in source["files"]
        ),
        "缺少 SQL 输入",
    )
    return {
        "sources": {
            "run": sha(HERE / "complete.json"),
            "sql": sha(__file__),
            "bars": {k: sha(p) for k, p in BARS.items()},
        },
        "duckdb": duckdb.__version__,
        "results": results,
        "cash_includes_receivables": True,
        "uses_saved_trades": True,
    }


def show():
    outcome = verify()
    if PATH.is_file():
        guard(read(PATH) == outcome, "SQL 核对记录不同")
    else:
        write(PATH, outcome, sealed=True)
    for k, data in outcome["results"].items():
        print(
            f"{k} · {data['accounts']} 个账户 · {data['days']:,} 账户日 · 最大差额 {data['max_money_error_fen']} 分 · 最大回撤差 {data['max_drawdown_error']:.3g}"
        )


if __name__ == "__main__":
    show()
