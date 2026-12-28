"""Independent prefix reconstruction, ledger and portable export checks."""

from copy import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from features import blocks, causal_adjustments, div
from flow import OUT, PLAN, REPORT
from flow.archive import prepare, review, rules
from flow.features import KINDS, VALUE, future, observed_context
from flow.learn import CREDIT, explain, fit_fold, matrix, schedule
from flow.margin import MANIFEST, build
from flow.pressure import from_panel
from flow.quotes import VALUES
from flow.quotes import run as quote_check
from flow.report import EXPORTS, FACTOR, payload, render
from flow.residual import DELTAS, MORE, correct, merged
from growth import CACHE
from growth.design import load
from ingest import sha
from reconcile import checked
from regime import RULES
from rotation import PLAN as ROTATION


def prefix(m, cut):
    """Drop all rows beyond the cut before rebuilding adjusted observations."""
    short = copy(m)
    p = short.panel = copy(m.panel)
    p.days = short.days = short.all_days = m.days[: cut + 1]
    d = short.last = p.days[-1]
    p.t = {day: i for i, day in enumerate(p.days)}
    for key, arr in vars(m.panel).items():
        if (
            isinstance(arr, np.ndarray)
            and arr.ndim == 2
            and arr.shape[0] == len(m.days)
        ):
            setattr(p, key, arr[: cut + 1])
    p.factor = causal_adjustments(p.c, p.prev)
    p.adj_open = p.o * p.factor / 100
    p.adv = pd.DataFrame(p.amount).rolling(20).mean().to_numpy()
    short.index = m.index.loc[:d].copy()
    short.actions = {k: v for k, v in m.actions.items() if k <= d}
    short.trend = {k: v for k, v in m.trend.items() if k <= d}
    short.sectors = {k: v for k, v in m.sectors.items() if k < d}
    return short


def asof_values(p, rows):
    """Rebuild single-day turnover and lagged valuation from keyed long tables."""
    col = ["code", "date", "turn", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]
    dates = p.days[-60:]
    after = dates[-1]
    frames = []
    for table in [CACHE / "values.parquet", VALUES]:
        frames.append(
            pd.read_parquet(
                table,
                columns=col,
                filters=[("date", ">=", dates[0]), ("date", "<=", after)],
            )
        )
    raw = pd.concat(frames, ignore_index=True)
    checked(
        not raw.duplicated(["date", "code"]).any() and raw.date.max() <= after,
        "估值键重复或跨日",
    )
    values = raw[raw.date == dates[-21]].set_index("code").reindex(rows.code)
    pe = values.peTTM.to_numpy()
    pb = values.pbMRQ.to_numpy()
    ps = values.psTTM.to_numpy()
    q = pd.DataFrame(
        {
            "ep": div(1.0, pe),
            "bp": div(1.0, pb),
            "sp": div(1.0, ps),
            "cfp": div(1.0, values.pcfNcfTTM.to_numpy()),
            "quality_proxy": np.where(pb > 0, div(pb, pe), np.nan),
            "margin_proxy": np.where(ps > 0, ps * div(1.0, pe), np.nan),
        },
        index=rows.index,
    )
    turn = raw.pivot(index="date", columns="code", values="turn").reindex(
        index=dates, columns=rows.code
    )

    def average(n, least):
        part = turn.tail(n)
        return part.mean().where(part.count() >= least).to_numpy()

    q["turn_20"] = average(20, 18)
    q["turn_ratio"] = div(average(5, 4), average(60, 58))
    return q


def inputs_at(m, cut, z, x):
    short = prefix(m, cut)
    p = short.panel
    rows = z[z.t.eq(cut)]
    expected = rows.execute.iloc[0] or short.last
    eligible = p.eligible(cut, short.universe.members(expected, short.last), short.cfg)
    np.testing.assert_array_equal(eligible, rows.j)
    np.testing.assert_array_equal(p.codes[eligible], rows.code)
    checked(
        rows.value_date.eq(p.days[-21]).all()
        and rows.industry_date.lt(short.last).all(),
        "滞后估值或行业日期错误",
    )
    technical = blocks(p, rows.t.to_numpy(), rows.j.to_numpy())
    technical = technical[x["technical"].columns].to_numpy(dtype=np.float32)
    np.testing.assert_array_equal(
        technical, x["technical"].loc[rows.index].to_numpy(dtype=np.float32)
    )
    pressure = from_panel(p, rows)
    industry = observed_context(short, short.last, rows, load(ROTATION), load(RULES))
    for df in (pressure, industry):
        pd.testing.assert_frame_equal(
            df, rows[df.columns], check_dtype=False, check_exact=True
        )
    prices = asof_values(p, rows)
    np.testing.assert_allclose(rows[prices.columns], prices, rtol=1e-11, atol=1e-10)
    # Use the original rolling arithmetic (Kahan summation) for ranks after
    # checking it numerically against a separate pivot and direct means.
    new = pd.concat(
        [pressure, industry, rows[[*VALUE, "turn_20", "turn_ratio"]]], axis=1
    )
    for key, names in KINDS.items():
        raw = new[names]
        ranked = raw if key == "market" else raw.rank(pct=True)
        np.testing.assert_array_equal(
            ranked.to_numpy(dtype="float32"), x[key].loc[rows.index].to_numpy()
        )
    return short


def clock_check(z, y, folds, params):
    """Use unique matured dates and finite labels as a separate regression oracle."""
    signal = z.t.to_numpy()
    end = y.rank_end.to_numpy()
    target = y.rank_label.to_numpy()
    checked(
        len(folds) == 128 and params["refit_weeks"] == 4 and params["horizon"] == 20,
        "训练时钟变化",
    )
    scored = z.loc[z["sample"] != "train", "t"].unique()
    rows = []
    for i, (cut, ids, test) in enumerate(folds):
        dates = scored[i * 4 : i * 4 + 4]
        checked(dates[0] == cut and len(dates) > 0, "训练日期错误")
        usable = (signal + 21 <= cut) & np.isfinite(target)
        mature = np.unique(signal[usable])[-params["train_weeks"] :]
        selected = np.flatnonzero(usable & np.isin(signal, mature))
        np.testing.assert_array_equal(ids, selected)
        np.testing.assert_array_equal(test, np.flatnonzero(np.isin(signal, dates)))
        checked(
            np.all(end[ids] == signal[ids] + 21) and np.max(end[ids]) <= cut,
            "训练期越界",
        )
        rows.extend(test)
    np.testing.assert_array_equal(rows, np.flatnonzero(z["sample"].ne("train")))


def refit(scores):
    (old, m), _, _, z, x, y = prepare()
    cfg = rules()
    params = cfg["learner"]
    folds = schedule(z, y, params)
    clock_check(z, y, folds, params)
    keep = z["sample"].ne("train")
    pd.testing.assert_frame_equal(
        z.loc[keep].reset_index(drop=True), scores[list(z)], check_exact=True
    )
    np.testing.assert_array_equal(y.gain[keep], scores.gain)
    r = load(OUT / "fits.json")["models"]
    registered = {(a["arm"], a["from"]): a for a in r}
    for cut, train, rows in folds:
        for name in cfg["blocks"]:
            fit = registered[name, m.days[cut]]
            checked(
                fit["n"] == len(train)
                and fit["predictions"] == len(rows)
                and fit["last_label"] == m.days[int(y.rank_end.iloc[train].max())],
                "登记的训练时间或数量异常",
            )
    # First fold, middle, last development refit, first recent refit, and current week.
    selection = [0, 50, 101, 102, 127]
    for i in selection:
        cut, train, _ = folds[i]
        day = m.days[cut]
        src = old if cut < len(old.days) else m
        short = inputs_at(src, cut, z, x)
        stop = int(np.searchsorted(z.t.to_numpy(), cut, side="right"))
        obs = z.iloc[:stop]
        test = np.flatnonzero(obs.t == cut)
        target = y.rank_label.iloc[:stop].to_numpy(copy=True)
        ends = y.rank_end.iloc[:stop].to_numpy()
        target[ends > cut] = np.nan
        checked(not np.isfinite(target[test]).any(), "截断后存在未知收益")
        # The two historical panels have independent local symbol maps.
        region = (
            obs["sample"].isin(["train", "dev"])
            if src is old
            else obs["sample"].isin(["recent", "snapshot"])
        )
        independent = future(short.panel, obs[region])
        np.testing.assert_array_equal(
            independent.rank_label.to_numpy(), target[region.to_numpy()]
        )
        tail = scores[scores.t == cut]
        prior = scores[scores.t <= cut].copy()
        prior.loc[prior.t + 21 > cut, "gain"] = np.nan
        extra, _ = correct(prior)
        np.testing.assert_allclose(
            extra.loc[tail.index, MORE + DELTAS],
            tail[MORE + DELTAS],
            rtol=0,
            atol=1e-12,
        )
        # Compact to exactly the training rows and the one visible cross-section.
        batch = np.r_[train, test]
        subset = {k: v.iloc[batch] for k, v in x.items()}
        tr = np.arange(len(train))
        now = np.arange(len(train), len(batch))
        for name, keys in cfg["blocks"].items():
            a, cols = matrix(subset, keys)
            values, model = fit_fold(
                a, target[batch], ends[batch], cut, tr, now, m.cfg["model"], len(cols)
            )
            info = registered[name, day]
            checked(
                info["width"] == len(cols)
                and info["sha256"]
                == sha256(model.model_to_string().encode()).hexdigest(),
                "截断后模型变化 " + name + " " + day,
            )
            np.testing.assert_allclose(values, tail[name], rtol=0, atol=1e-12)
            if name == "combined":
                parts = explain(model, a[now], subset, values)
                np.testing.assert_allclose(
                    parts, tail[CREDIT + ["bias"]], rtol=0, atol=1e-10
                )
        print("仅按当时可见数据复算一致", day, len(test), "只", flush=True)


def check_report(data, csvs):
    receipt = load(EXPORTS)
    checked(
        receipt["version"] == data["version"]
        and receipt["factor_hash"] == sha(FACTOR)
        and receipt["margin_hash"] == sha(MANIFEST)
        and receipt["plan"] == sha(PLAN)
        and receipt["books"] == sha(OUT / "completed.json")
        and receipt["extension"] == sha(OUT / "residual/complete.json")
        and receipt.get("exchange") == data.get("exchange", {}).get("receipt"),
        "看板引用的输入版本已变化",
    )
    checked(
        all(sha(REPORT / k) == v for k, v in receipt["files"].items()),
        "已发布的文件变化",
    )
    with TemporaryDirectory(prefix="verify-flow-report-") as folder:
        rebuilt = render(data, csvs, Path(folder))
        checked(
            rebuilt == receipt["files"],
            "重建的看板与已发布版本有差异 "
            + repr([k for k, v in rebuilt.items() if v != receipt["files"].get(k)]),
        )
    link = '<a id="flowLink" href="flow.html">'
    checked(link in (REPORT / "index.html").read_text(), "缺少研究首页入口")
    checked(
        data["trading_allowed"] is False
        and data["proof"]["error_fen"] == 0
        and len(csvs["accounts"]) == 54
        and len(csvs["windows"]) == 1971
        and data["accounts_n"] == 2025
        and len(csvs["inputs"]) == 181
        and data["coverage"]["last"] < data["coverage"]["signal"],
        "账本或名单不完整",
    )


def verify(replay=False):
    from flow.replay import rebuild, rebuild_corrections

    if replay:
        rebuild()
        rebuild_corrections()
    for label, parent, count in (
        ("reproduction.json", "completed.json", 1575),
        ("correction_reproduction.json", "residual/complete.json", 450),
    ):
        if (OUT / label).is_file():
            receipt = load(OUT / label)
            checked(
                receipt["inputs"] == sha(OUT / parent)
                and receipt["accounts"] == count
                and receipt["max_error_fen"] == 0,
                "隔离重建凭证已过期",
            )
    quote_check(fetch=False)
    _, audit = build(verify=True)
    print("融资原件、整数金额和交易日一致", audit["summary"], flush=True)
    z, books = merged(*review())
    refit(z)
    if (OUT / "exchange/complete.json").is_file():
        from flow.history import reproduce
        from flow.history_verify import verify as check_history

        if replay or not (OUT / "exchange_reproduction.json").is_file():
            reproduce()
        check_history(z)
    data, csvs = payload(z, books)
    check_report(data, csvs)
    print(
        "资金与多因子复核完成",
        data["models"],
        "次拟合",
        data["accounts_n"],
        "个账户",
        len(load(EXPORTS)["files"]),
        "份导出文件",
    )
