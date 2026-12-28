"""Cross-check broker estimates using PDFium's text runs independently of pdfminer's coordinates."""

import re
import unicodedata

import pypdfium2 as pdfium

from disclosures.infer import clean
from surprise import cents
from surprise.consensus import SUBJECT, decimal_value, narrative, resolve
from surprise.pdf_guard import preflight

# A table with two adjacent financial statements in one header, missing years or
# an unlabeled net income line is ambiguous. Discard it even when amounts look plausible.
LABEL = r"(?:" + SUBJECT + r"|归母公司所有者的净利润|归母股东净利润)"
AMOUNT_ROW = re.compile(
    rf"^(?P<label>{LABEL})\s*(?:\(\s*(?:人民币\s*)?(?P<unit>百万元|亿元|百万)\s*\))?\s+"
    r"(?P<amounts>[-−‐(),.0-9 ]+)$"
)
YEARS = re.compile(r"(?<!\d)(20\d{2})([EFA]?)(?!\d)")
MISSED = {"首页未定位证券代码", "未自动定位明确年度及归母金额"}


def text_pages(path, count=4):
    preflight(path)
    pages = []
    with pdfium.PdfDocument(path) as doc:
        for i in range(min(len(doc), count)):
            page = doc[i]
            text = page.get_textpage()
            try:
                body = text.get_text_bounded()
            finally:
                text.close()
                page.close()
            pages.append(
                [
                    unicodedata.normalize("NFKC", s.strip())
                    for s in body.splitlines()
                    if s.strip()
                ]
            )
    return pages


def annual_headers(line, year):
    matches = YEARS.findall(line.upper())
    if not 3 <= len(matches) <= 6:
        return None
    idx = len(matches) - 3
    for j, (y, suffix) in enumerate(matches):
        if int(y) != year + j - idx:
            return None
        if suffix not in (("", "A") if j < idx else ("E", "F")):
            return None
    return idx


def line_table(lines, year, page):
    for i, h in enumerate(lines):
        idx = annual_headers(h, year)
        if idx is None:
            continue
        context = clean("".join(lines[max(0, i - 2) : i + 1]))
        global_unit = bool(
            re.search(
                r"单位:?(?:人民币)?百万元|科目\(百万元\)|利润表\(百万元\)", context
            )
        )
        for j in range(i + 1, min(len(lines), i + 32)):
            initial = clean(lines[j])
            if len(YEARS.findall(initial)) >= 3 or initial.startswith(
                ("资料来源", "数据来源")
            ):
                break
            if not re.match(LABEL, initial):
                continue
            for span in range(1, 4):
                row = " ".join(lines[j : j + span])
                m = AMOUNT_ROW.fullmatch(row)
                if not m:
                    continue
                unit = m["unit"] or ("百万元" if global_unit else None)
                if not unit or (global_unit and unit == "亿元"):
                    break
                if unit == "百万":
                    if "人民币" not in row:
                        break
                    unit = "百万元"
                amounts = [decimal_value(x) for x in m["amounts"].split()]
                if len(amounts) != idx + 3 or None in amounts:
                    continue
                yield {
                    "page": page,
                    "unit": unit,
                    "amount": amounts[idx],
                    "profit": cents(amounts[idx], unit),
                    "method": "年度表格逐行复核",
                }
                break


def issuer(pages, code, name):
    if not pages or not name:
        return False
    head = clean("".join(pages[0]))[:1800]
    return clean(name) in head and bool(
        re.search(r"(?<!\d)" + re.escape(code) + r"(?!\d)", head)
    )


def independent(pages, code, name, period):
    if not issuer(pages, code, name):
        return {"reason": "无可验证的证券代码和简称"}
    year = int(period[:4])
    found = []
    for i, lines in enumerate(pages[:4], 1):
        found.extend(line_table(lines, year, i))
        found.extend(
            {**x, "method": "年度正文复核"}
            for x in narrative(clean("".join(lines)), year, i)
        )
    return resolve(found)


def confirmed(pages, code, period, prior):
    """Check page-level tokens only. Column and amount association is a separate question."""
    if not pages or len(pages) < prior["page"] or code not in clean("".join(pages[0])):
        return False
    body = clean("".join(pages[prior["page"] - 1])).replace(",", "")
    year = period[:4]
    unit = prior["unit"]
    amount = prior["amount"].replace(",", "")
    return bool(
        (unit in body or (unit == "百万元" and "人民币百万" in body))
        and (amount in body or (amount.startswith("-") and f"({amount[1:]})" in body))
        and re.search(LABEL, body)
        and (
            re.search(year + "[EF]", body)
            or ("正文" in prior["method"] and year[2:] in body)
        )
    )


def reconcile_report(path, code, name, period, primary):
    """Only for the unlabelled earlier cohort. Never replace an explicit conflict."""
    if primary.get("reason") and primary["reason"] not in MISSED:
        return primary
    pages = text_pages(path)
    second = independent(pages, code, name, period)
    reason = None
    if primary.get("profit") is None:
        if second.get("profit") is not None:
            return {**primary, **second}
        return primary
    if not confirmed(pages, code, period, primary):
        reason = "第二解析器未能核实页内字段"
    elif second.get("reason") == "不同页或表格与正文金额冲突":
        reason = "第二解析器发现表格与正文冲突"
    elif second.get("profit") is not None:
        x, y = primary["profit"], second["profit"]
        if x * y < 0 or abs(x - y) > max(abs(x) * 0.015, 100_000_000):
            reason = "两种解析结果冲突"
    if reason:
        return {**primary, "amount": None, "profit": None, "reason": reason}
    check = (
        "页内核对"
        if second.get("profit") is None
        else "双读一致"
        if second["profit"] == primary["profit"]
        else "页内核对，精度差"
    )
    return {**primary, "method": primary["method"] + " · " + check}
