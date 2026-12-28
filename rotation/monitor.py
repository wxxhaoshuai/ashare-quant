"""Observation-only complete weeks. Keep any newer partial week out of ranking."""

from datetime import date
from types import SimpleNamespace

import pandas as pd

from features import Market, Panel, weekly_indices
from reconcile import checked
from regime import forward
from rotation.factors import build


def age(day, vintage):
    return (date.fromisoformat(day) - date.fromisoformat(vintage)).days


def timely(day, sectors):
    asof = max((d for d in sectors if d < day), default=None)
    return asof is not None and 0 < age(day, asof) <= 100


def append_week(out, m, day, plan, source, previous=True):
    checked(timely(day, m.sectors), "行业分类过期或缺失")
    week, _, _ = build(m, day, plan)
    prev = {e["name"]: e["rank"] for e in out[-1]["rows"]} if out and previous else {}
    for r in week["rows"]:
        r["previous"] = prev.get(r["name"])
    out.append({**week, "source": source, "execute": None})


class Session:
    def __init__(self, day, codes):
        self.day, self.codes = day, codes

    def members(self, signal, asof):
        checked(self.day == signal == asof, "legacy membership unavailable")
        return sorted(self.codes)


def observations(spec):
    m = Market("all")
    days = [m.days[t] for t in weekly_indices(m.days) if m.days[t] > "2024-12-31"]
    last = m.days[-1]
    later = next((d for d in m.all_days if d > last), None)
    if (
        later
        and date.fromisoformat(later).isocalendar()[:2]
        != date.fromisoformat(last).isocalendar()[:2]
    ) or (not later and date.fromisoformat(last).weekday() == 4):
        days.append(last)
    out = []
    for day in days:
        append_week(out, m, day, spec, "历史观察")
    checked(out and out[0]["signal"] > "2024-12-31", "unexpected part of study")
    blocked = []
    for receipt in sorted(forward.STORE.glob("*/*/receipt.json")):
        info = forward.verify(receipt.parent)
        d = info["session"]
        if d <= last:
            continue
        reasons = list(info["reasons"])
        if not timely(d, m.sectors):
            reasons.append("行业快照已超过 100 天")
        codes, _ = forward.dual_list(receipt.parent, d)
        if timely(d, m.sectors):
            vintage = m.industry(d)
            if not all(vintage.get(c) for c in codes):
                reasons.append("成分股分类缺失")
        if reasons or not info["observation"]:
            blocked.append({"day": d, "reasons": reasons or ["没有完整周报"]})
            continue
        dates, _ = forward.window(
            pd.read_parquet(receipt.parent / "calendar.parquet"), d
        )
        batch = SimpleNamespace(
            panel=Panel(pd.read_parquet(receipt.parent / "bars.parquet"), dates),
            universe=Session(d, codes),
            cfg=m.cfg,
            sectors=m.sectors,
        )
        contiguous = age(d, out[-1]["signal"]) <= 7
        if d > out[-1]["signal"]:
            append_week(out, batch, d, spec, "手动存档", previous=contiguous)
    return {
        "series": out,
        "blocked": [r for r in blocked if r["day"] > out[-1]["signal"]],
    }
