"""Cross-check the early CSI 300 snapshots with audited year-end holdings of 510300.

Not used for either selecting stocks or valuing the backtests. No provider
file, membership, accounting item or strategy is rewritten by this audit.
"""

import argparse
import re
import subprocess
from datetime import datetime
from decimal import Decimal

import pandas as pd
import pdfplumber

from fund_checks import POSITION
from growth.design import load
from ingest import DATA, ROOT, SHANGHAI, sha, write_json
from paper import immutable
from reconcile import checked
from universe import Universe

STORE = DATA / "growth_audit"
REPORT = ROOT / "reports" / "growth_prices.json"
PAGES = {
    "2017-12-29": (56, 64),
    "2018-12-28": (55, 63),
    "2019-12-31": (58, 66),
    "2020-12-31": (121, 130),
}
SOURCES = {
    "2019-12-31": "https://www.sse.com.cn/disclosure/fund/announcement/c/2020-03-30/510300_2019_n.pdf",
    "2020-12-31": "https://pdf.dfcfw.com/pdf/H2_AN202103311479175022_1.pdf",
    "2017-12-29": "https://pdf.dfcfw.com/pdf/H2_AN201803281112576902_1.pdf",
    "2018-12-28": "https://www.sse.com.cn/disclosure/fund/announcement/c/2019-03-27/510300_2018_n.pdf",
}


def document(day, online=False):
    pdf = STORE / f"{day}.pdf"
    receipt = pdf.with_suffix(".json")
    source = SOURCES[day]
    if online and not pdf.exists() and not receipt.exists():
        STORE.mkdir(exist_ok=True)
        data = subprocess.check_output(
            ["curl", "--proto", "=https", "-fsS", "--max-time", "60", "--retry", "2", source]
        )
        checked(data.startswith(b"%PDF-") and len(data) > 100000, "not an annual report")
        with pdf.open("xb") as f:
            f.write(data)
        write_json(
            receipt,
            dict(
                day=day,
                url=source,
                sha256=sha(pdf),
                received=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
            ),
        )
    meta = load(receipt)
    checked(meta["day"] == day and meta["url"] == source and meta["sha256"] == sha(pdf), "changed PDF")
    return pdf


def headings(day):
    with pdfplumber.open(document(day)) as pdf:
        title = re.sub(r"\s", "", pdf.pages[0].extract_text())
        checked(
            "华泰柏瑞沪深300交易型开放式指数证券投资基金" + day[:4] + "年年度报告" in title, title[:100]
        )
        print(day, len(pdf.pages), title[:48], flush=True)
        for page in pdf.pages[1:6]:
            for line in page.extract_text().splitlines():
                if re.search(r"(股票投资明细|投资组合报告|流通受限|暂时停牌|期末持有)", line):
                    print(page.page_number, line.strip()[-85:], flush=True)


def cents(s):
    return int(Decimal(s.replace(",", "")) * 100)


def statement(day):
    """Include every line in section 8.3. The complete sum must equal the disclosed sector total."""
    first, last = PAGES[day]
    sector_sum = None
    rows = {}
    reading = ended = False
    with pdfplumber.open(document(day)) as doc:
        header = re.sub(r"\s", "", doc.pages[0].extract_text())
        checked(
            "华泰柏瑞沪深300交易型开放式指数证券投资基金" + day[:4] + "年年度报告" in header
            and day[:4] + "年12月31日" in header,
            "wrong fund or statement date",
        )
        for page in doc.pages[first - 1 : last]:
            for line in page.extract_text().splitlines():
                if not reading:
                    if line.startswith("合计 "):
                        sector_sum = cents(line.split()[1])
                    if line.startswith("8.3 ") and "所有股票投资明细" in line:
                        reading = True
                    continue
                if line.startswith("8.4 "):
                    ended = True
                    break
                hit = POSITION.match(line)
                if not hit:
                    continue
                rank, digits, _, amount, fair, _ = hit.groups()
                code = ("sh." if digits.startswith("6") else "sz.") + digits
                n = int(amount.replace(",", ""))
                v = cents(fair)
                checked(
                    code not in rows and int(rank) == len(rows) + 1 and n > 0 and v > 0,
                    "invalid ETF line",
                )
                rows[code] = dict(rank=int(rank), page=page.page_number, shares=n, fair_fen=v)
            if ended:
                break
    checked(
        ended and sector_sum and sum(r["fair_fen"] for r in rows.values()) == sector_sum,
        f"incomplete 8.3 holdings table {day}",
    )
    return rows, sector_sum


def compare():
    universe = Universe()
    checks = []
    detail = []
    for day, (a, b) in PAGES.items():
        rows, total = statement(day)
        members = set(universe.members(day, day))
        checked(
            len(members) == 300 and len(members - set(rows)) == 0, f"historical members missing {day}"
        )
        bars = pd.read_parquet(DATA / "dev/bars.parquet", filters=[("date", "=", day)]).set_index(
            "code"
        )
        checked(bars.index.is_unique and not (members - set(bars.index)), "missing closing values")
        matched = 0
        for c in sorted(members):
            entry = rows[c]
            price = int(bars.at[c, "close"])
            gap = entry["shares"] * price - entry["fair_fen"]
            checked(gap == 0, f"{day} {c} valuation differs by {gap} fen")
            detail.append(dict(day=day, code=c, **entry, price_fen=price, gap_fen=gap))
            matched += 1
        checks.append(
            dict(
                day=day,
                source=SOURCES[day],
                sha256=sha(document(day)),
                section="8.3",
                pages=[a, b],
                report_lines=len(rows),
                all_positions_fen=total,
                matched=matched,
                exact=matched,
                additional_holdings=sorted(set(rows) - members),
            )
        )
        print(day, "持仓表", len(rows), "行 · 成分股市值核对一致", matched, "项", flush=True)
    result = dict(
        explanation="华泰柏瑞沪深300ETF 四份年度报告第 8.3 节。各期全部股票市值和第 8.2 节行业合计一致。只对当期历史名单内的 300 只计算股数乘未复权收盘价，其他持仓单列。基金可持有非成分股，持仓表不能单独证明指数名单或实际成交。",
        used_for_training=False,
        used_for_prices=False,
        statements=checks,
        positions=len(detail),
        unique_names=len({r["code"] for r in detail}),
        max_difference_fen=max(abs(r["gap_fen"]) for r in detail),
    )
    path = STORE / "comparison.parquet"
    frame = pd.DataFrame(detail)
    if path.exists():
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path), check_exact=True)
    else:
        frame.to_parquet(path, index=False)
    result["details_sha256"] = sha(path)
    immutable(REPORT, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--headings", action="store_true")
    args = p.parse_args()
    for d in SOURCES:
        document(d, args.fetch)
        if args.headings:
            headings(d)
    if not args.headings:
        compare()
