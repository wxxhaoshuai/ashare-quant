"""Seal a paper forecast before its label exists. Never refresh or overwrite a published forecast."""

import os
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

from growth.design import load
from ingest import DATA, sha
from reconcile import checked
from surprise import HOME, ROOT, SEASONS, STORE, day, digest, now
from surprise.archive import RAW
from surprise.database import connect, encode, insert, query
from surprise.estimate import estimate, quarter_start
from surprise.events import compare
from universe import Universe

SEALED = STORE / "sealed"


def target_for(stamp):
    date = day(stamp[:10])
    return date[:4] + "-" + SEASONS[(int(date[5:7]) - 1) // 3]


def plan(db, stamp):
    """Members are fixed at the beginning of the study quarter, including subsequent deletions."""
    date = day(stamp[:10])
    target = target_for(stamp)
    cut = quarter_start(target)
    names = {s[3:] for s in Universe().members(cut, cut)}
    blocked = set()
    for row in query(
        db,
        """SELECT code,period,date FROM filings WHERE kind!='other' AND date<=?
          AND observed<=? AND (period=? OR (period IS NULL AND date>=?))
          UNION SELECT code,period,date FROM financial WHERE period=? AND date<=? AND observed<=?""",
        (date, stamp, target, cut, target, date, stamp),
    ):
        blocked.add(row["code"])
    candidates = names - blocked
    predicted, info = estimate(db, date, target=target, received=stamp)
    forecasts = []
    for code in sorted(candidates):
        item = predicted.get((code, target))
        if item is None:
            continue
        checked(
            item["actual"] is None and item["label_day"] is None and item["cut"] == cut,
            "封存混入既有披露",
        )
        _, band = compare(0, 0, item["estimate"])
        forecasts.append(
            {
                k: item[k]
                for k in (
                    "code",
                    "period",
                    "cut",
                    "base_period",
                    "base",
                    "estimate",
                    "last_label",
                    "latest_data",
                    "train_n",
                )
            }
            | {"band": band}
        )
    checked(forecasts, "本季没有可封存的预测")
    return {
        "period": target,
        "sealed": stamp,
        "cut": cut,
        "universe": len(names),
        "previously_reported": sorted(names & blocked),
        "insufficient": sorted(candidates - {r["code"] for r in forecasts}),
        "rows": forecasts,
        "training": info["audits"],
        "parameters": info["parameters"],
    }


def validate_seal(path):
    block = load(path)
    payload = block["forecast"]
    checked(
        path.name == target_for(payload["sealed"]) + ".json"
        and datetime.fromisoformat(payload["sealed"]) <= datetime.fromisoformat(now())
        and block["sha256"] == digest(encode(payload).encode()),
        "前瞻封存校验不符",
    )
    for name, key in payload["inputs"].items():
        p = (ROOT / name).resolve()
        checked(p.is_relative_to(ROOT) and sha(p) == key, "封存时的输入已变更")
    return payload


def seal():
    """Only today's archived information may create a new seal. This command does not fetch data."""
    from surprise.build import checked_record

    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
    stamp = now()
    target = target_for(stamp)
    path = SEALED / (target + ".json")
    if path.exists():
        validate_seal(path)
        print("本季度已封存，保留首次预测", path)
        return
    record = checked_record()
    checked(record["as_of"] == stamp[:10], "请先更新当天的财务快照并离线建库")
    inputs = {}
    for source in ("figures", "catalog", "current"):
        matching = []
        for p in sorted((RAW / source).glob("*/complete.json")):
            info = load(p)
            key = str(p.relative_to(ROOT))
            checked(
                record["inputs"].get(key) == sha(p), "公告或财务快照已更新，需重新建库"
            )
            inputs[key] = sha(p)
            if info["end"] == stamp[:10] and info["vintage"] == stamp[:10]:
                matching.append(p)
        checked(matching, "封存需要当日的完整公告与财务批次")
    for p in [DATA / "universe.json", HOME / "estimate.py"]:
        checked(
            record["inputs"].get(str(p.relative_to(ROOT))) == sha(p),
            "成分或模型版本与当前数据库不一致",
        )
        inputs[str(p.relative_to(ROOT))] = sha(p)
    with closing(connect()) as db:
        payload = plan(db, stamp)
    checked(stamp[:10] == now()[:10], "封存跨越自然日，请重新检查")
    payload.update(inputs=inputs)
    body = encode(
        {"forecast": payload, "sha256": digest(encode(payload).encode())}
    ).encode()
    SEALED.mkdir(exist_ok=True, parents=True)
    # Atomic, exclusive publication. A concurrent command cannot replace an existing seal.
    with tempfile.TemporaryDirectory(dir=SEALED) as tmp:
        draft = Path(tmp) / path.name
        draft.write_bytes(body)
        validate_seal(draft)
        os.link(draft, path)
    print(
        "已封存",
        target,
        len(payload["rows"]),
        "个预期，另有",
        len(payload["previously_reported"]),
        "只已有披露或报告期待核",
    )
    print(path)


def replay(db, as_of):
    summaries = []
    first = {}
    for r in query(
        db,
        """SELECT code,period,min(date) AS earliest FROM (
          SELECT code,period,date FROM financial WHERE substr(observed,1,10)<=?
          UNION ALL
          SELECT code,period,date FROM filings WHERE kind!='other' AND substr(observed,1,10)<=?
        ) WHERE date<=? GROUP BY code,period""",
        (as_of, as_of, as_of),
    ):
        first[r["code"], r["period"]] = r["earliest"]
    actuals = {
        (r["code"], r["period"]): r
        for r in query(
            db,
            "SELECT * FROM financial WHERE kind='actual' AND substr(observed,1,10)<=?",
            (as_of,),
        )
    }
    for file in sorted(SEALED.glob("*.json")):
        fixed = validate_seal(file)
        stamp = fixed["sealed"]
        checked(stamp[:10] <= as_of, "不能使用截止日之后封存的预期")
        check = plan(db, stamp)
        checked(
            check == {k: v for k, v in fixed.items() if k != "inputs"},
            "封存的输入条件无法复现",
        )
        checksum = sha(file)
        mature = wins = 0
        for row in fixed["rows"]:
            out = dict(row, sealed=stamp, seal_sha=checksum, state="等待财报")
            key = row["code"], row["period"]
            label = actuals.get(key)
            if first.get(key, "9999-12-31") <= stamp[:10] or (
                label and label["observed"] <= stamp
            ):
                out["state"] = "存在更早披露，隔离"
            elif label and label["known_day"] and label["known_day"] <= as_of:
                value = label["low"]
                direction, _ = compare(value, value, row["estimate"])
                out.update(
                    state="已有财报",
                    result_day=max(label["known_day"], label["observed"][:10]),
                    actual=value,
                    direction=direction,
                )
                mature += 1
                wins += int(abs(row["estimate"] - value) < abs(row["base"] - value))
            insert(db, "forward_book", out)
        summaries.append(
            {
                "period": fixed["period"],
                "cut": fixed["cut"],
                "sealed": stamp,
                "sha": checksum,
                "n": len(fixed["rows"]),
                "universe": fixed["universe"],
                "excluded": len(fixed["previously_reported"]),
                "insufficient": len(fixed["insufficient"]),
                "mature": mature,
                "wins": wins,
            }
        )
    db.commit()
    return summaries
