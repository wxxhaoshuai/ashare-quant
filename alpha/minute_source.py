"""Incremental serial public BaoStock requests, kept independent of trading and annual releases."""

import argparse
import fcntl
import json
import re
import signal
import time
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from ingest import ROOT, bs, checkpoint, connect, request, sha

BASE = ROOT / "data/alpha/minutes"
SCORES = ROOT / "artifacts/flow/scores.parquet"
COLS = "date,time,code,open,high,low,close,volume,amount,adjustflag"
SEGMENTS = [
    ("2026-10-16", "2026-12-11"),
    ("2026-01-01", "2026-10-15"),
    ("2025-01-03", "2025-12-31"),
    ("2024-01-01", "2024-12-27"),
    ("2023-01-01", "2023-12-31"),
    ("2021-12-31", "2022-12-31"),
]
START, STOP = SEGMENTS[-1][0], SEGMENTS[0][1]
# Frozen, separate observation only. Never a member of SEGMENTS or history.
SHADOW_DAY = "2026-12-25"
SHADOW_SESSION = "2026-12-28"
SHADOW_SIGNAL = "artifacts/forward/signals/2026-12-25.json"
SHADOW_MANIFEST = "data/forward/daily/2026-12-25/manifest.json"
SHADOW_PRIOR = {
    SHADOW_SIGNAL: "ff06e9bae989f00bb60c38177b70942e81e9d065a2bfca5cbd2213aec22641cf",
    SHADOW_MANIFEST: "24d5092fec018f5618bf86ac890654d6ee6fba2b16a7b13dc76563f3dc602f6e",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def stocks():
    """The only information read from the pick archive is each signal-day membership."""
    x = pd.read_parquet(SCORES, columns=["signal", "code", "sample"])
    x = x[
        x["sample"].isin(["dev", "recent", "snapshot"]) & x.signal.between(START, STOP)
    ].copy()
    require(
        x.signal.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
        and x.code.str.fullmatch(r"(?:sz\.[03]|sh\.6)[0-9]{5}").all()
        and not x.duplicated(["signal", "code"]).any()
        and x.signal.min() == START
        and x.signal.max() == STOP
        and x.groupby("signal").size().min() >= 200,
        "信号日名单异常",
    )
    return x.sort_values(["signal", "code"]).reset_index(drop=True)


def shadow_inputs():
    """Use only membership, date, daily checksum, and that day's unadjusted bars."""
    from forward.daily import read

    for name, digest in SHADOW_PRIOR.items():
        require(sha(ROOT / name) == digest, "研究观察名单或日线凭据变化 " + name)
    plan = json.loads((ROOT / SHADOW_SIGNAL).read_bytes())["plan"]
    frame, members, info = read(SHADOW_DAY)
    codes = sorted(plan["stocks"])
    require(
        plan["signal"] == SHADOW_DAY
        and plan["session"] == SHADOW_SESSION
        and info["sha256"] == plan["daily"]["sha256"] == SHADOW_PRIOR[SHADOW_MANIFEST]
        and len(codes) == 300
        and codes == sorted(members.code)
        and all(re.fullmatch(r"(?:sz\.[03]|sh\.6)[0-9]{5}", code) for code in codes),
        "研究观察池与已封存日线不一致",
    )
    chosen = frame[frame.date.eq(SHADOW_DAY) & frame.code.isin(codes)]
    require(
        sorted(chosen.code) == codes
        and chosen.tradestatus.all()
        and chosen.open_active.all(),
        "研究观察日线不完整或含停牌",
    )
    return pd.DataFrame(
        {"signal": SHADOW_DAY, "code": codes, "sample": "shadow"}
    ), chosen


def batch_keys(x, limit_day=START):
    if limit_day == SHADOW_DAY:
        require(
            x.signal.eq(SHADOW_DAY).all() and x["sample"].eq("shadow").all(),
            "禁止历史与独立观察混用",
        )
        for code in x.code:
            yield code, SHADOW_DAY, SHADOW_DAY, [SHADOW_DAY]
        return
    for t0, t1 in SEGMENTS:
        if t1 < limit_day:
            continue
        part = x[x.signal.between(t0, t1)]
        for code, z in part.groupby("code", sort=True):
            yield code, z.signal.min(), z.signal.max(), z.signal.tolist()


def source_path(code, left, right):
    root = BASE / "shadow" / SHADOW_DAY if left == right == SHADOW_DAY else BASE
    return root / "raw" / code / f"{left}_{right}.parquet"


def check_frame(df, code, left, right):
    require(
        df.columns.tolist() == COLS.split(",")
        and len(df) >= 1
        and df[["code", "date", "adjustflag"]].notna().all(axis=None)
        and df.code.eq(code).all()
        and df.date.between(left, right).all()
        and df.adjustflag.eq("3").all()
        and df.date.is_monotonic_increasing,
        f"非预期分钟数据 {code} {left} {right}",
    )


def read_source(path):
    receipt = json.loads(path.with_suffix(".json").read_bytes())
    require(
        receipt.get("source") == "BaoStock" and receipt["sha256"] == sha(path),
        "原始记录与摘要不一致 " + path.name,
    )
    df = pd.read_parquet(path)
    require(
        receipt["rows"] == len(df) and receipt["fields"] == list(df), "原件记录数不一致"
    )
    code = path.parent.name
    require(
        bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}", path.stem)),
        "文件日期无效",
    )
    left, right = path.stem.split("_")
    check_frame(df, code, left, right)
    return df


def full_page_complete(data, code, left, right):
    """Distinguish a complete 125-session interval (6,000 bars) from an SDK page cutoff."""
    if len(data) % 2000:
        return True
    from alpha.minute_factors import ENDS

    segment = "all" if left >= "2025-01-03" else "dev"
    sessions = pd.read_parquet(
        ROOT / "data" / segment / "bars.parquet",
        columns=["date", "tradestatus"],
        filters=[("date", ">=", left), ("date", "<=", right), ("code", "=", code)],
    )
    dates = sorted(sessions.loc[sessions.tradestatus.eq(True), "date"])
    return (
        bool(dates)
        and dates[0] == left
        and dates[-1] == right
        and len(dates) == len(set(dates))
        and len(data) == len(dates) * len(ENDS)
        and data.date.tolist() == [d for d in dates for _ in ENDS]
        and data.time.tolist() == [d.replace("-", "") + t for d in dates for t in ENDS]
    )


def download(code, left, right):
    path = source_path(code, left, right)

    def produce():
        data = request(
            bs.query_history_k_data_plus,
            code,
            COLS,
            left,
            right,
            frequency="5",
            adjustflag="3",
        )
        check_frame(data, code, left, right)
        # The BaoStock SDK may signal a page read failure as an ordinary end of data.
        require(
            data.date.min() == left
            and data.date.max() == right
            and full_page_complete(data, code, left, right),
            f"原件日期异常，或接口分页疑似截断 {code} {left} {right} (rows={len(data)})",
        )
        return data

    return checkpoint(path, produce)


@contextmanager
def serial_access():
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / "fetch.lock").open("a") as file:
        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("已有采集进程运行，禁止并发查询") from None
        try:
            yield
        finally:
            fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def release():
    signal.alarm(15)
    try:
        bs.logout()
    except (TimeoutError, OSError):
        pass
    finally:
        signal.alarm(0)


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def harvest(limit_day=START):
    pool = shadow_inputs()[0] if limit_day == SHADOW_DAY else stocks()
    jobs = list(batch_keys(pool, limit_day))
    with serial_access():
        active = False
        errors = []
        consecutive = 0
        start = time.monotonic()
        calls = 0
        print(stamp(), len(jobs), "串行查询区间（含已缓存）", flush=True)
        try:
            for i, (code, left, right, _days) in enumerate(jobs, 1):
                path = source_path(code, left, right)
                if path.exists() and path.with_suffix(".json").exists():
                    receipt = json.loads(path.with_suffix(".json").read_bytes())
                    require(sha(path) == receipt["sha256"], "原始记录异常，停止写入")
                    continue
                try:
                    if not active:
                        connect()
                        active = True
                    if download(code, left, right):
                        calls += 1
                    consecutive = 0
                except (TimeoutError, ConnectionError, OSError, ValueError) as exc:
                    if active:
                        release()
                        active = False
                    print(
                        stamp(),
                        "本轮跳过",
                        code,
                        left,
                        right,
                        str(exc)[:100],
                        flush=True,
                    )
                    errors.append((code, left, right))
                    consecutive += 1
                    if consecutive >= 4 or "10001011" in str(exc):
                        raise
                    time.sleep(2 * consecutive)
                if i % 10 == 0 or calls < 5 or i == len(jobs):
                    print(
                        stamp(),
                        f"{i}/{len(jobs)} 新增 {calls} 失败 {len(errors)} {code} {left}..{right} 用时 {time.monotonic() - start:.1f}s",
                        flush=True,
                    )
        finally:
            if active:
                release()
        require(not errors, "部分原件缺失，稍后重试 " + str(errors[:10]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch", action="store_true", required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--shadow",
        action="store_true",
        help="仅 2026-12-25 独立观察，输出在 shadow/ 子目录",
    )
    mode.add_argument(
        "--from", dest="first", choices=[d[0] for d in SEGMENTS], default=START
    )
    args = cli.parse_args()
    harvest(SHADOW_DAY if args.shadow else args.first)
