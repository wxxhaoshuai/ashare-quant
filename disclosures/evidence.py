"""Independent primary-source reader. Never accepts a predicted amount or a review label."""

import re
from decimal import Decimal

import pdfplumber

from disclosures.collect import collect
from disclosures.infer import clean

TITLE = re.compile(r"业绩(?:预告|预盈|预亏|预增|预减|预降|预损)")
REVISION = re.compile("更正|修正|补充|取消|撤销|变更|更新|修订|撤回|终止")
ACCOUNT = r"归属于(?:上市公司股东|母公司所有者|母公司股东)的净(?:利润|亏损)"
PERIODS = {
    "前3季度": "09-30",
    "前三季度": "09-30",
    "第一季度": "03-31",
    "一季度": "03-31",
    "半年度": "06-30",
    "上半年": "06-30",
    "年度": "12-31",
    "度": "12-31",
}
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,14})(?:\.[0-9]{1,6})?"
AMOUNT = re.compile(
    rf"(?:(?P<side>盈利|亏损):?)?(?:约为|约|为)?(?:人民币)?(?P<a>{NUMBER})(?P<u>亿元|万元)?"
    rf"(?:(?:–|—|~|至|到|-)(?:约为|约|为)?(?:人民币)?(?P<b>{NUMBER})(?P<v>亿元|万元)?)?"
)
NARRATIVE = re.compile(
    rf"(?P<account>{ACCOUNT})(?:预计)?(?:为|约为|约|:)(?:人民币)?"
    rf"{NUMBER}(?:万元|亿元)(?:(?:到|至|~|–|—|-)(?:人民币)?{NUMBER}(?:万元|亿元))?"
    r"(?=[。,;\n]|$)"
)


def period(head):
    m = re.search(r"(20\d\d)年(" + "|".join(PERIODS) + ")", head)
    if m:
        return f"{m[1]}-{PERIODS[m[2]]}"
    if m := re.search(r"(20\d\d)年(?:业绩快报暨)?业绩预", head):
        return f"{m[1]}-12-31"
    return None


def identity(first):
    first = clean(first)
    header = re.split(
        r"本公司|公司及董事会|公司董事会及|重要内容提示|一、", first[:220], 1
    )[0]
    code = re.search(r"(?:证券|股票)代码:([036]\d{5})(?!\d)", header)
    name = re.search(
        r"(?:证券|股票)简称:([^、,:]{1,14}?)(?=公告|证券代码|债券代码|、)", header
    )
    kind = "other"
    if TITLE.search(header):
        kind = "correction" if REVISION.search(header) else "forecast"
    return {
        "kind": kind,
        "code": code[1] if code else None,
        "name": name[1] if name else None,
        "period": period(header) if kind != "other" else None,
    }


def amount(cell, account, unit_hint=None):
    """Parse an entire cell. Magnitude and sign must be sourced locally, never inferred from a trend."""
    if not re.fullmatch(ACCOUNT, account):
        return None
    found = AMOUNT.fullmatch(cell)
    if not found:
        return None
    units = {x for x in (found["u"], found["v"], unit_hint) if x}
    if len(units) != 1 or not units.issubset({"亿元", "万元"}):
        return None
    if found["b"] and found["u"] and not (found["v"] or unit_hint):
        return None
    a = Decimal(found["a"].replace(",", ""))
    b = Decimal((found["b"] or found["a"]).replace(",", ""))
    if a * b < 0 or (
        found["side"] == "盈利" and (a < 0 or b < 0 or account.endswith("亏损"))
    ):
        return None
    if account.endswith("亏损") or found["side"] == "亏损":
        a, b = -abs(a), -abs(b)
    low, high = sorted((a, b))
    return {
        "low": format(low, "f"),
        "high": format(high, "f"),
        "unit": units.pop(),
        "point": not bool(found["b"]),
        "cell": cell,
        "account": account,
        "page": 1,
    }


def table_cell(page, table, first, expected):
    cells = [[clean(c or "") for c in row] for row in table.extract()]
    if len(cells) < 2:
        return None
    head = cells[0]
    if head == ["本报告期"] and len(cells) >= 3:
        # Some PDFs border only the middle column. Recover the adjacent label by coordinates.
        top, bottom = table.rows[1].cells[0], table.rows[2].cells[0]
        if not top or not bottom or not cells[2][0].startswith("比上年同期"):
            return None
        if "项目本报告期上年同期" not in first:
            return None
        account = clean(
            page.crop((page.bbox[0], top[1], top[0], bottom[3])).extract_text() or ""
        )
        return amount(cells[1][0], account)
    if (
        len(head) < 3
        or head[0] != "项目"
        or "上年同期" not in head
        or (head[1] != "本报告期" and (not expected or period(head[1]) != expected))
    ):
        return None
    stop = head.index("上年同期")
    if stop < 2 or any(head[2:stop]):
        return None
    matching = [row for row in cells[1:] if re.fullmatch(ACCOUNT, row[0])]
    if len(matching) != 1:
        return None
    row = matching[0]
    units = re.search(
        r"单位:(?:人民币)?(万元|亿元)项目" + re.escape(head[1]) + r"上年同期", first
    )
    return amount("".join(row[1:stop]), row[0], units[1] if units else None)


def narrative(first, expected):
    """Accept only an explicitly dated current-report statement, before adjusted/prior-period lines."""
    if not expected:
        return None
    for m in NARRATIVE.finditer(first):
        prefix = re.split("[。;]", first[: m.start()])[-1][-100:]
        if "上年同期" in prefix[-16:] or re.search(
            "扣非|扣除非经常性|更正前|调整前|上年度", prefix
        ):
            continue
        if period(prefix) != expected:
            continue
        cell = m[0][len(m["account"]) :].lstrip(":")
        if result := amount(cell, m["account"]):
            return {**result, "layout": "正文"}
    return None


def evidence(doc, identity_fields):
    if identity_fields["kind"] != "forecast" or not identity_fields["period"]:
        return None
    first, expected = clean(doc["pages"][0]), identity_fields["period"]
    if not first or doc.get("truncated"):
        return None
    with pdfplumber.open(collect(doc)[0]) as pdf:
        page = pdf.pages[0]
        hits = [
            x
            for t in page.find_tables()
            if (x := table_cell(page, t, first, expected)) is not None
        ]
    if len(hits) == 1:
        return {**hits[0], "layout": "表格"}
    if hits:
        return None
    return narrative(first, expected)


def reason(pages, quote):
    """Only a short verbatim span inside an identified reasons section can be displayed."""
    if not isinstance(quote, str) or not quote:
        return None
    text = clean(quote)
    opening = re.search(
        r"(?:业绩(?:变动|变化|预增|预减|预亏|预盈|预降|预损)(?:的)?(?:主要)?原因(?:说明)?)",
        "".join(clean(page) for page in pages),
    )
    if not opening:
        return None
    start = opening.end()
    full = "".join(clean(p) for p in pages)
    end = re.search(
        r"(?:[四五六七八]、|风险提示|其他相关说明|备查文件|特此公告)", full[start:]
    )
    stop = start + end.start() if end else len(full)
    # Keep the longest supported leading clause up to 20 chars, never paraphrase a model quote.
    for span in re.split(r"[。,;!?]", text):
        piece = span[:20]
        if not 10 <= len(piece) <= 20 or not re.fullmatch(
            r"[\w、%·“”()《》\-]+", piece
        ):
            continue
        pos = full.find(piece, start, stop)
        if pos == -1:
            continue
        offset = 0
        for i, page in enumerate(pages, 1):
            offset += len(clean(page))
            if offset >= pos + len(piece) and piece in clean(page):
                return {"page": i, "text": piece}
    return None
