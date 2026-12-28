"""An explicit incremental update. No scheduler, broker action or cloud inference."""

from datetime import date, timedelta

from reconcile import checked
from surprise import START, day, now
from surprise.archive import periods, snapshot
from surprise.forward import SEALED, validate_seal
from surprise.pdfs import fetch
from surprise.sources import snapshots


def ranges(today, manifests, seals):
    """Recheck the frozen cohort's reporting quarter while covering the gap since last update."""
    day(today)
    covered = {k: max(r["end"] for r in items) for k, items in manifests.items()}
    checked(max(covered.values()) <= today, "现有归档日期晚于本地日期")
    # Always include at least the latest closed reporting period. On a Q1 update
    # this also fetches Q4 results, even when the previous update was in Q1.
    finished = periods(START, covered["figures"])
    checked(finished, "缺少最近完整报告期")
    start = (date.fromisoformat(covered["catalog"]) - timedelta(days=14)).isoformat()
    starts = {
        "catalog": max(START, min([start] + [s["cut"] for s in seals])),
        "figures": min([finished[-1]] + [s["period"] for s in seals]),
        "current": today,
    }
    plan = []
    for family, begin in starts.items():
        cached = any(
            r["end"] == r["vintage"] == today and r["start"] <= begin
            for r in manifests[family]
        )
        plan.append({"source": family, "start": begin, "end": today, "cached": cached})
    return plan


def refresh(preview=False):
    manifests = {
        k: [m for _, m in snapshots(k)] for k in ("catalog", "figures", "current")
    }
    seals = [validate_seal(path) for path in sorted(SEALED.glob("*.json"))]
    today = now()[:10]
    plan = ranges(today, manifests, seals)
    print("手动更新 ·", today, "· 不调用云端或 GPU，不修改封存记录")
    for r in plan:
        print(
            r["source"],
            r["start"],
            "至",
            r["end"],
            "已存快照" if r["cached"] else "需获取",
        )
    if preview:
        print("仅预览。执行时还将补存本段公告原件，离线重建数据库与看板。")
        return
    for r in plan:
        if not r["cached"]:
            snapshot(r["source"], r["start"], today, today)
    begin = next(r["start"] for r in plan if r["source"] == "catalog")
    for year in range(int(begin[:4]), int(today[:4]) + 1):
        # Keep yearly batches bounded. Old files are only checked, never requested twice.
        fetch(max(begin, f"{year}-01-01"), min(today, f"{year}-12-31"), 5000, "catalog")
    checked(now()[:10] == today, "采集跨过午夜，请用新日期补齐快照")
    from surprise.build import run

    run()
