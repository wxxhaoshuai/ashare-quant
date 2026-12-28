"""Construct the historical CSI 300 panel from public, dated constituent changes."""

import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date

import lxml.html
import pandas as pd
import pdfplumber

from fetch_notices import ARCHIVE, IDS
from ingest import DATA, RAW, THROUGH, sha, write_json
from membership import MembershipReplay

# The CSI notice specified the delisting as effective date. The SSE later confirmed the date.
MERGERS = {
    15546: ("2025-02-26", "2025-03-04"),
    1006022: ("2025-08-29", "2025-09-05"),
    3006227: ("2026-10-12", "2026-10-19"),
}


def identifier(value):
    if not re.fullmatch(r"[036]\d{5}", value):
        raise ValueError(f"invalid A share: {value!r}")
    return ("sh." if value.startswith("6") else "sz.") + value


def fingerprint(codes):
    return hashlib.sha256("\n".join(sorted(c[-6:] for c in codes)).encode()).hexdigest()


def calendar():
    table = pd.read_parquet(RAW / "calendar.parquet")
    return table.loc[table.is_trading_day == "1", "calendar_date"].tolist()


@dataclass(frozen=True)
class Event:
    source: str
    stated: str
    known: str
    effective: str
    added: tuple[str, ...]
    removed: tuple[str, ...]


def read_change(num, days):
    obj = json.loads((ARCHIVE / f"{num}.json").read_bytes())["data"]
    doc = lxml.html.fromstring(obj["content"])
    body = "".join(doc.text_content().split())
    announced = known = obj["publishDate"]
    if num in MERGERS:
        known, effective = MERGERS[num]
        table = pd.read_excel(ARCHIVE / f"{num}.xlsx", header=None, dtype=str)
        (row,) = table.loc[table[0].eq("000300")].values.tolist()
        out, inc = [row[2]], [row[table.iloc[0].tolist().index("调入")]]
        count = 1
    else:
        match = re.search(r"(\d{4})年(\d+)月(\d+)日(收[盘市]后生效|调整)", body)
        if not match:
            raise ValueError(f"cannot read date from {num}")
        reported = str(date(*map(int, match.groups()[:3])))
        effective = days[bisect_right(days, reported)] if match[4].startswith("收") else reported
        count = int(re.search(r"沪深300指数更换(\d+)只", body)[1])
        pdf = ARCHIVE / f"{num}.pdf"
        if pdf.exists():
            with pdfplumber.open(pdf) as src:
                page = src.pages[0]
                if "沪深300指数样本调整名单" not in "".join(page.extract_text().split())[:60]:
                    raise ValueError("unrecognized table title")
                rows = page.extract_tables()[0]
        elif num in (12590, 12583, 4003, 3855, 4272):
            book = pd.ExcelFile(next(ARCHIVE.glob(f"{num}.xls*")))

            def extract(sheet):
                df = book.parse(sheet, dtype=str)
                return df.loc[df["指数代码"] == "000300", "证券代码"].tolist()

            out, inc = extract("调出"), extract("调入")
            rows = None
        else:
            tab = next(
                t
                for t in doc.xpath("//table")
                if "".join(t.text_content().split()).startswith("调出名单调入名单")
            )
            rows = [
                ["".join(td.text_content().split()) for td in tr.xpath("./td|./th")]
                for tr in tab.xpath("./tr|./tbody/tr")
            ]
        if rows is not None:
            if "".join(filter(None, rows[0])).replace(" ", "") != "调出名单调入名单":
                raise ValueError(f"unknown headings in {num}")
            out = [r[0] for r in rows[2:]]
            inc = [r[2] for r in rows[2:]]
    if not (len(out) == len(inc) == count and announced <= known < effective and effective in days):
        raise ValueError(f"date or count mismatch for {num} {known} {effective}, {count}/{len(inc)}")
    return Event(
        str(num), announced, known, effective, tuple(map(identifier, inc)), tuple(map(identifier, out))
    )


def anchor():
    table = pd.read_excel(ARCHIVE / "members-2026-12-14.xls", dtype=str)
    if set(table.iloc[:, 0]) != {"20261211"} or set(table.iloc[:, 1]) != {"000300"}:
        raise ValueError("need official 20261211 anchor")
    codes = set(map(identifier, table.iloc[:, 4]))
    if len(codes) != len(table) or len(table) != 300:
        raise ValueError("invalid official member count")
    return codes


def all_events(days):
    # Early mergers. Do not use a retrospective effective date as the publication date.
    # Freeze the two unverified intervals until a matching historical vendor snapshot.
    extra = [
        Event(
            "2015-05-checkpoint",
            "2015-05-25",
            "2015-05-25",
            "2015-05-25",
            ("sz.000738", "sz.300003"),
            ("sh.600832", "sh.601299"),
        ),
        Event(
            "cninfo-1201871229",
            "2015-12-29",
            "2015-12-29",
            "2015-12-30",
            ("sz.001979",),
            ("sz.000024",),
        ),
        Event(
            "2017-02-checkpoint",
            "2017-02-20",
            "2017-02-20",
            "2017-02-20",
            ("sh.600549",),
            ("sh.600005",),
        ),
    ]
    return sorted(
        extra + [read_change(n, days) for n in IDS if n != 3006324], key=lambda e: e.effective
    )


FROZEN = [("2015-05-20", "2015-05-25"), ("2017-02-14", "2017-02-20")]


def blocked(day):
    return any(a <= day <= b for a, b in FROZEN)


def build():
    days = calendar()
    events = all_events(days)
    codes = anchor()
    for event in reversed(events):
        incoming, outgoing = set(event.added), set(event.removed)
        if incoming - codes or outgoing & codes:
            raise ValueError(f"reversal conflict {event.source}")
        codes = codes - incoming | outgoing
    initial = "2015-03-15"
    if codes != set(pd.read_parquet(RAW / "vendor" / f"{initial}.parquet").code):
        raise ValueError("initial checkpoint disagrees with official reconstruction")
    records = []

    def snapshot(dt, release, source):
        records.append(
            dict(
                effective=dt,
                known=release,
                source=source,
                sha256=fingerprint(codes),
                codes=sorted(codes),
            )
        )

    snapshot(initial, initial, "2015-03-checkpoint")
    for event in events:
        change = MembershipReplay.from_change(
            base_session=date.fromisoformat(days[bisect_left(days, event.effective) - 1]),
            effective_session=date.fromisoformat(event.effective),
            published_on=date.fromisoformat(event.known),
            base=codes,
            added=event.added,
            removed=event.removed,
        )
        codes = change.after
        snapshot(event.effective, event.known, event.source)
    if codes != anchor():
        raise ValueError("round trip failed")
    audits = []
    for path in sorted((RAW / "vendor").glob("*.parquet")):
        vendor = pd.read_parquet(path)
        dt = path.stem
        if dt < initial:
            continue
        record = next(r for r in reversed(records) if r["effective"] <= dt)
        official = set(record["codes"])
        earlier = records[records.index(record) - 1]
        delta = len(official - set(vendor.code))
        delayed = delta > 0 and set(vendor.code) == set(earlier["codes"])
        if delta and not delayed:
            raise ValueError(f"unexplained checkpoint {dt}")
        audits.append(
            {
                "requested": dt,
                "vendor_date": vendor.updateDate.iloc[0],
                "count_different": delta,
                "matches_prior_list": delayed,
                "frozen": blocked(dt),
                "reconstructed_sha256": record["sha256"],
                "input_sha256": sha(path),
            }
        )
    for dt, expected in [
        ("2021-06-11", "ec70d247a44777843dadc86886f999ec89438613919813996325d202e3d87bd8"),
        ("2021-06-15", "70c639d339b42f8c3988766236c42758ddeaf64e0b673ad74ec7bba6f74d4602"),
    ]:
        if next(r["sha256"] for r in reversed(records) if r["effective"] <= dt) != expected:
            raise ValueError(f"case study failed {dt}")
    write_json(DATA / "universe.json", records)
    write_json(DATA / "checks.json", audits)
    return records, audits


class Universe:
    def __init__(self, records=None):
        self.records = records or json.loads((DATA / "universe.json").read_bytes())
        self.dates = [r["effective"] for r in self.records]
        if self.dates != sorted(set(self.dates)):
            raise ValueError("unexpected membership vintages")
        for r in self.records:
            if (
                len(set(r["codes"])) != 300
                or len(r["codes"]) != 300
                or fingerprint(r["codes"]) != r["sha256"]
            ):
                raise ValueError("invalid membership snapshot")

    def members(self, session, known_by):
        if session > THROUGH or known_by > session or session < self.dates[0]:
            raise ValueError("outside audited coverage")
        record = self.records[bisect_right(self.dates, session) - 1]
        if known_by <= record["known"] or blocked(session) or blocked(known_by):
            raise ValueError("membership unavailable at cutoff")
        return tuple(record["codes"])


if __name__ == "__main__":
    records, audits = build()
    print(
        len(records),
        "vintages",
        len(audits),
        "checkpoints",
        [(a["requested"], a["count_different"]) for a in audits if a["count_different"]],
    )
