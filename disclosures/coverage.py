"""Display-only historical issuer metadata and the separate six-issuer test."""

from datetime import date

import pandas as pd

from assemble import quarter_dates
from disclosures import HOME, OUT
from disclosures.batch import NEW
from disclosures.validate import score
from growth.collect import checked_file
from growth.design import load
from ingest import RAW, sha
from reconcile import checked


def link_industries(data):
    """No trading claim is tied to the URL date. Used only for filtering documents."""
    dates = quarter_dates(True)
    used = {}
    for r in data["rows"]:
        r.update(industry=None, industry_date=None)
        d = max((d for d in dates if d < r["date"]), default=None)
        if (
            not d
            or not r["code"]
            or (date.fromisoformat(r["date"]) - date.fromisoformat(d)).days > 100
        ):
            continue
        if d not in used:
            path = checked_file(RAW / "sectors" / f"{d}.parquet")
            frame = pd.read_parquet(path)
            checked(
                frame.updateDate.max() <= d and frame.code.is_unique,
                "bad classification vintage",
            )
            used[d] = frame.set_index("code")
        table = used[d]
        k = ("sh." if r["code"].startswith("6") else "sz.") + r["code"]
        if k in table.index:
            issuer = table.loc[k]
            if isinstance(issuer.industry, str) and issuer.industry:
                r.update(industry=issuer.industry, industry_date=d)
            if not r["name"] and isinstance(issuer.code_name, str):
                r["name"] = issuer.code_name
                r["name_from_snapshot"] = True


def companies(data):
    rows = [r for r in data["rows"] if r["group"] == NEW]
    if not rows:
        return
    protocol = OUT / "new_issuers_protocol.json"
    record = OUT / "new_issuers_labels.json"
    labels = HOME / "company_labels.json"
    names = {r["code"] for r in rows}
    seen = {r["code"] for r in data["rows"] if r["group"] in ("首批", "扩展")}
    checked(
        len(rows) == len(names) == 6 and names.isdisjoint(seen),
        "not a distinct set of companies",
    )
    if protocol.exists() or record.exists():
        frozen = load(protocol)
        pinned = load(record)
        checked(
            all(sha(HOME / f) == key for f, key in frozen["locks"].items())
            and pinned["protocol"] == sha(protocol)
            and pinned["labels"] == sha(labels)
            and frozen["time"]
            < pinned["time"]
            < next(r["finished"] for r in data["sessions"] if r["group"] == NEW),
            "测试规则或标签存档发生变化",
        )
        data["company_trial"] = {
            "locked": frozen["time"],
            "protocol": sha(protocol),
            "targets": sha(labels),
        }
    data["evaluation"][NEW] = score(rows, load(labels))
