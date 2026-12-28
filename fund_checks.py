"""Audit quotes against public ETF account statements. No information here enters the strategy."""

import argparse
import json
import re
import subprocess
import tempfile
import time
from datetime import datetime
from decimal import Decimal

import pandas as pd
import pdfplumber

from ingest import DATA, ROOT, SHANGHAI, sha, write_json
from reconcile import checked
from universe import Universe

DOCUMENTS = {
    "2021-12-31": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2022-03-31/510300_20220331_2_q8W7xQBl.pdf",
    "2022-12-30": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2023-03-31/510300_20230331_TLSG.pdf",
    "2023-12-29": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-03-30/510300_20240330_437H.pdf",
    "2024-12-31": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-03-31/510300_20250331_07Z1.pdf",
    "2025-12-31": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-03-31/510300_20260331_W6CZ.pdf",
    "2026-06-30": "https://static.howbuy.com/gkxx/ggfile/2026/2026-8/2026-08-29/5497945.pdf",
}
CACHE = DATA / "audit_etf"


def download():
    CACHE.mkdir(parents=True, exist_ok=True)
    for date, url in DOCUMENTS.items():
        target = CACHE / f"{date}.pdf"
        receipt = target.with_suffix(".json")
        if target.exists() and receipt.exists():
            meta = json.loads(receipt.read_bytes())
            checked(meta["url"] == url and sha(target) == meta["sha256"], "statement archive changed")
            continue
        with tempfile.NamedTemporaryFile(dir=CACHE) as tmp:
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "-fsS",
                    "--max-time",
                    "45",
                    "--retry",
                    "2",
                    url,
                    "-o",
                    tmp.name,
                ],
                check=True,
            )
            raw = tmp.read()
            checked(raw.startswith(b"%PDF-") and len(raw) > 100000, "expected a public fund report")
            target.write_bytes(raw)
            write_json(
                receipt,
                dict(
                    url=url,
                    date=date,
                    sha256=sha(target),
                    size=len(raw),
                    received=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
                ),
            )
            print(date, len(raw), "bytes", flush=True)
        time.sleep(1)


SECTIONS = [(99, 108), (181, 189), (86, 95), (60, 68), (63, 71), (48, 56)]
POSITION = re.compile(
    r"^\s*(\d{1,4})\s+(\d{6})\s+(.+?)\s+([0-9,]+)\s+([0-9,]+\.\d{2})\s+([\d.]+|-)\s*$"
)


def entries(day, start, last):
    path = CACHE / f"{day}.pdf"
    meta = json.loads(path.with_suffix(".json").read_bytes())
    checked(sha(path) == meta["sha256"] and meta["url"] == DOCUMENTS[day], "bad report digest")
    rows = {}
    with pdfplumber.open(path) as doc:
        header = re.sub(r"\s", "", doc.pages[0].extract_text())
        title = day[:4] + ("年年度报告" if day[5:7] == "12" else "年中期报告")
        checked("华泰柏瑞沪深300交易型开放式指数证券投资基金" + title in header, "wrong statement")
        for i in range(start - 1, last):
            for line in doc.pages[i].extract_text().splitlines():
                if re.match(r"^[78]\.3\.2|^[78]\.4\s", line):
                    return rows
                hit = POSITION.match(line)
                if not hit:
                    continue
                no, digits, _, n, v, _ = hit.groups()
                c = ("sh." if digits.startswith("6") else "sz.") + digits
                checked(c not in rows, "duplicate ETF row")
                value = int(Decimal(v.replace(",", "")) * 100)
                shares = int(n.replace(",", ""))
                checked(shares > 0 and value > 0, "invalid fund position")
                rows[c] = (shares, value, int(no), i + 1)
    return rows


def restricted_positions(dt):
    # The 2026 interim accounts use a distinct fair value for locked allotments.
    # Extract quantities and separate values from the report, never from a price difference.
    result = {}
    if dt != "2026-06-30":
        return result
    with pdfplumber.open(CACHE / f"{dt}.pdf") as doc:
        for i in range(31, 39):
            for block in doc.pages[i].extract_tables():
                for row in block:
                    data = [re.sub(r"\s", "", s or "") for s in row]
                    if len(data) != 11 or data[4] not in ("定向增发流通受限", "询价转让流通受限"):
                        continue
                    code = ("sh." if data[0].startswith("6") else "sz.") + data[0]
                    shares = int(data[7].replace(",", ""))
                    fair = int(Decimal(data[9].replace(",", "")) * 100)
                    checked(
                        shares * int(Decimal(data[6]) * 100) == fair and code not in result,
                        "locked value",
                    )
                    result[code] = (shares, fair, i + 1)
    checked(len(result) == 4, "verify restricted lot parsing")
    return result


def compare():
    u = Universe()
    report = []
    details = []
    for (dt, url), (start, last) in zip(DOCUMENTS.items(), SECTIONS, strict=True):
        ranks = entries(dt, start, last)
        locked = restricted_positions(dt)
        expected = set(u.members(dt, dt))
        tag = "dev" if dt[:4] < "2025" else "all"
        quotes = pd.read_parquet(DATA / tag / "bars.parquet", filters=[("date", "=", dt)]).set_index(
            "code"
        )
        pairs = sorted(set(ranks) & expected)
        different = []
        nonintegral = []
        for c in pairs:
            n, value, rank, page = ranks[c]
            close = int(quotes.loc[c, "close"])
            reserved, discounted, annotation = locked.get(c, (0, 0, 0))
            checked(0 <= reserved < n, "no comparable non-allotted balance")
            gap = value - discounted - (n - reserved) * close
            item = dict(
                date=dt,
                code=c,
                rank=rank,
                page=page,
                shares=n,
                restricted=reserved,
                restricted_value_fen=discounted,
                annotation_page=annotation,
                fair_value_fen=value,
                close_fen=close,
                valuation_gap_fen=gap,
            )
            details.append(item)
            if gap:
                (different if (value - discounted) % (n - reserved) == 0 else nonintegral).append(c)
        summary = dict(
            date=dt,
            url=url,
            sha256=sha(CACHE / f"{dt}.pdf"),
            identified=len(ranks),
            segregated=sorted(locked),
            matched_members=len(pairs),
            exact=len(pairs) - len(different) - len(nonintegral),
            unmatched=sorted(expected - set(ranks)),
            not_members=sorted(set(ranks) - expected),
            different=different,
            nonintegral=nonintegral,
        )
        print(
            {
                k: v if not isinstance(v, list) else (len(v), v[:4])
                for k, v in summary.items()
                if k not in ["url", "sha256"]
            },
            flush=True,
        )
        report.append(summary)
    pd.DataFrame(details).to_parquet(CACHE / "comparison.parquet", index=False)
    write_json(
        ROOT / "reports" / "price-check.json",
        dict(
            source="华泰柏瑞沪深300ETF 定期报告中的指数投资明细，仅用于事后复核",
            test="剔除附注单独估值的限售批次后，剩余股数 × 未复权收盘价 = 剩余公允价值，单位为分。2026 年中报第 34、36 页单列四笔。停牌股票仅比对期末估值，不代表能够交易。基金报告不参与信号或定价。",
            dates=report,
            unique_stocks=len({r["code"] for r in details}),
            exact=sum(r["exact"] for r in report),
            matched=sum(r["matched_members"] for r in report),
        ),
    )
    checked(
        all(r["exact"] == 300 and r["identified"] == 300 for r in report), "review price comparison"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    if p.parse_args().fetch:
        download()
    compare()
