"""CPU-only reproduction of the two frozen tree models. In-memory, never deployed."""

import gc
import hashlib
import json
import resource
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from alpha import OLD, ROOT
from alpha import safeguard as safe
from alpha.common import guard, read, sha
from flow import archive, learn
from forward import daily, scores


def compare(pred, expected, label):
    pred = np.asarray(pred, float)
    expected = np.asarray(expected, float)
    guard(
        pred.shape == expected.shape
        and pred.ndim == 1
        and len(expected) > 0
        and np.isfinite(pred).all()
        and np.array_equal(pred, expected),
        "重训评分未逐项复现 " + label,
    )
    return {"rows": len(pred), "max_error": float(np.abs(pred - expected).max())}


def live_arrays():
    """Only access feature rows on the archived date, after fitting is complete."""
    data, members, meta = daily.read(safe.SIGNAL)
    ctx = scores._context(
        *scores._validate(safe.SIGNAL, data, members, meta),
        members,
        meta["industry_day"],
    )
    table, inputs = scores._features(ctx, members.set_index("code").name)
    signal = read(ROOT / f"artifacts/forward/signals/{safe.SIGNAL}.json")
    guard(
        signal["key"] == safe.KEY
        and table.code.tolist() == sorted(signal["plan"]["stocks"]),
        "开盘计划或股票顺序变更",
    )
    return inputs, pd.DataFrame([signal["plan"]["stocks"][c] for c in table.code])


def measure():
    """Replay precisely the final available vintage of each model, without optimizing."""
    start = perf_counter()
    safe.verify_inputs()
    frozen = scores._models(safe.SIGNAL)
    plan = archive.rules()
    archived = archive.check_scores()
    archived = archived.loc[archived.signal == scores.FIT].reset_index(drop=True)
    print("只读核验训练来源，按原有日期重新生成输入", flush=True, file=sys.stderr)
    markets, _, baseline, z, x, y = archive.prepare()
    cfg = plan["learner"]
    days = markets[1].days
    params = {**markets[1].cfg["model"], "train_weeks": cfg["train_weeks"]}
    del markets, baseline
    gc.collect()
    cut, train, test = learn.schedule(z, y, cfg)[-1]
    ends = y.rank_end.to_numpy()
    label = y.rank_label.to_numpy()
    guard(
        days[cut] == scores.FIT
        and days[cut] < safe.SIGNAL
        and z.t.to_numpy()[train].max() < cut
        and np.all(z.t.to_numpy()[test] == cut)
        and np.array_equal(z.code.to_numpy()[test], archived.code.to_numpy()),
        "重训末期日期或股票池不符",
    )
    ready = perf_counter()
    trained = {}
    results = {}
    for arm in scores.ARMS:
        expected = frozen[arm]
        matrix, cols = learn.matrix(x, plan["blocks"][arm])
        col_hash = hashlib.sha256(json.dumps(cols).encode()).hexdigest()
        guard(
            expected["n"] == len(train)
            and expected["predictions"] == len(test)
            and col_hash == expected["columns_sha256"]
            and days[int(ends[train].max())] == expected["last_label"] <= scores.FIT,
            "训练期特征或数据时钟不符",
        )
        begin = perf_counter()
        pred, model = learn.fit_fold(
            matrix, label, ends, cut, train, test, params, expected["width"]
        )
        elapsed = perf_counter() - begin
        serial = model.model_to_string().encode()
        guard(
            serial == (OLD / "models" / expected["model"]).read_bytes(),
            "重训模型字节不符 " + arm,
        )
        results[arm] = {
            "inputs": len(cols),
            "n": len(train),
            "fit_test_seconds": round(elapsed, 3),
            "model": expected["model"],
            "sha256": expected["sha256"],
            "last_label": expected["last_label"],
            "fit_prediction": compare(pred, archived[arm], arm),
        }
        trained[arm] = model
        del matrix
    del x, y, z
    gc.collect()
    live, recorded = live_arrays()
    for arm, model in trained.items():
        rows, cols = learn.matrix(live, plan["blocks"][arm])
        guard(
            hashlib.sha256(json.dumps(cols).encode()).hexdigest()
            == frozen[arm]["columns_sha256"],
            "观察日字段顺序有变化",
        )
        prediction = model.predict(rows, num_threads=2)
        audit = compare(prediction, recorded[arm], arm + " 观察周")
        actual = pd.Series(prediction).rank(method="min", ascending=False)
        guard(
            np.array_equal(actual.to_numpy(), recorded[arm + "_rank"].to_numpy()),
            "首日排名不符",
        )
        results[arm]["observation"] = audit
    safe.verify_inputs()
    guard(frozen == scores._models(safe.SIGNAL), "训练期间归档变化")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "models": results,
        "fit": scores.FIT,
        "signal": safe.SIGNAL,
        "key": safe.KEY,
        "fits_sha256": sha(OLD / "fits.json"),
        "seconds": round(perf_counter() - start, 3),
        "prepare_seconds": round(ready - start, 3),
        "peak_mib": round(rss / (2**20 if sys.platform == "darwin" else 1024), 1),
        "read_only": True,
    }


def show():
    audit = measure()
    print(
        "本机 CPU 复训 · LightGBM · 模型日期",
        audit["fit"],
        "· 评分核对",
        audit["signal"],
    )
    for key, name in [("price", "原价量"), ("combined", "多因子")]:
        x = audit["models"][key]
        print(
            f"{name} · {x['inputs']} 项输入 · {x['n']:,} 条样本 · 训练和首批评分 {x['fit_test_seconds']:.3f} 秒 · 模型字节相同"
        )
        print(
            f"末次训练后 {x['fit_prediction']['rows']} 个评分、观察日 {x['observation']['rows']} 个评分与排名均复现"
        )
    print(
        f"含读取、生成特征和复核共 {audit['seconds']:.2f} 秒 · 进程峰值 {audit['peak_mib']:.1f} MiB"
    )
    print("使用冻结的最后一轮训练期。不更换模型、写入模拟盘或评价未来盈利。")
