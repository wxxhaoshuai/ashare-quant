"""Read performance bulletins independently of the vendor's figures and the model."""

import re

from disclosures.evidence import ACCOUNT, NUMBER, REVISION
from disclosures.infer import clean
from surprise.sources import title_period


def identity(first):
    head = first[:240]
    code = re.search(
        r"(?:证券代码(?:\(A/H\))?|股票代码|A股代码):?([036]\d{5})(?!\d)", head
    )
    title = head.split("业绩快报")[0]
    # Only use the year right next to the period, not the year in an announcement number.
    year = re.search(r"20\d{2}年.{0,9}$", title)
    term = year[0] if year else ""
    if not term:
        rev = re.search(
            r"(?<!\d)(年(?:年度|度|半年度|前三季度|第一季度))业绩快报(?:公告)?(20\d\d)(?!\d)",
            head,
        )
        if rev:
            term = rev[2] + rev[1]
    if re.search("(?<!前)(?:第三|三)季度", term):
        term = ""
    return {
        "kind": "flash_correction" if REVISION.search(head) else "flash",
        "code": code[1] if code else None,
        "period": title_period(term + "业绩快报") if term else None,
    }


def indirect(title):
    # Keep subsidiary notices in the archive. Do not interpret their numbers as the parent's.
    return bool(
        re.search(
            r"子公司|参股公司|控股企业|附属公司|关于(?:披露)?(?!本公司|公司|自身|20\d{2}年)[\u4e00-\u9fff]{2,21}20\d{2}年",
            title,
        )
    )


def compact(cells):
    """Collapse split PDF columns by their positions, without shifting across a blank value."""
    rows = [r for r in cells if any(r)]
    if not rows:
        return []
    head = rows[0]
    if (
        len(head) >= 9
        and head[1] == "项目"
        and head[4]
        and head[7]
        and not any(head[i] for i in [0, 2, 3, 5, 6, 8])
    ):
        rows = [
            ["".join(row[i : i + 3]) for i in range(0, len(row), 3)] for row in rows
        ]
    elif (
        len(head) > 4
        and head[0] == "项目"
        and not any(head[1:3])
        and head[3]
        and head[4].startswith("上年同期")
    ):
        rows = [["".join(row[:3]), *row[3:]] for row in rows]
    return rows


def period_of_column(column):
    m = re.fullmatch(r"(20\d{2})年0?1(?:月)?(?:[-—~–]+|至)0?(3|6|9|12)月", column)
    if m:
        return (
            m[1] + "-" + {"3": "03-31", "6": "06-30", "9": "09-30", "12": "12-31"}[m[2]]
        )
    return title_period(column)


def value(cells, unit, expected):
    cells = compact(cells)
    if not cells or len(cells[0]) < 3 or not expected:
        return None
    head = cells[0]
    previous = str(int(expected[:4]) - 1) + expected[4:]
    if not (
        head[0] in ("项目", "科目", "")
        and (head[2].startswith("上年同期") or period_of_column(head[2]) == previous)
    ):
        return None
    current = re.sub(r"\((?:未经审计|未审计)\)$", "", head[1])
    if (
        current not in ("本报告期", "本期", "本期累计", "本报告期累计")
        and period_of_column(current) != expected
    ):
        return None
    hits = []
    for i, row in enumerate(cells[1:], 1):
        if not row or len(row) < 2:
            continue
        account = re.sub("^归属(?!于)", "归属于", row[0])
        s = row[1]
        if (
            account.startswith("归属")
            and "净利" not in account
            and i + 1 < len(cells)
            and len(cells[i + 1]) > 1
            and not (s and cells[i + 1][1])
        ):
            account += cells[i + 1][0]
            s = s or cells[i + 1][1]
        own = re.search(r"\((?:人民币)?(百万元|亿元|万元|千元|元)\)$", account)
        if own:
            account = account[: own.start()]
        if not re.fullmatch(ACCOUNT + "|归属于本行股东的净利润", account):
            continue
        if (own and unit and unit != own[1]) or (not own and not unit):
            return None
        cell = s
        if re.fullmatch(r"\([0-9.,]+\)", s):
            s = "-" + s[1:-1]
        if not re.fullmatch(NUMBER, s):
            return None
        n = s.replace(",", "")
        if account.endswith("亏损"):
            n = "-" + n.lstrip("+-")
        hits.append(
            {
                "low": n,
                "high": n,
                "unit": own[1] if own else unit,
                "cell": cell,
                "account": account,
                "column": head[1],
                "page": 1,
                "point": True,
                "layout": "快报本期列",
            }
        )
    return hits[0] if len(hits) == 1 else None


def read(page, first, doc):
    if (
        doc["kind"] != "flash"
        or not doc.get("code")
        or not doc["period"]
        or indirect(first[:180])
    ):
        return None
    units = set(
        re.findall(r"(?:金额)?单位:(?:人民币)?(百万元|亿元|万元|千元|元)", first)
    )
    if len(units) > 1 or re.search("港元|港币|美元", first[:420]):
        return None
    unit = units.pop() if units else None
    candidates = []
    for table in page.find_tables():
        cells = [[clean(v or "") for v in row] for row in table.extract()]
        hit = value(cells, unit, doc["period"])
        if hit:
            candidates.append(hit)
    return candidates[0] if len(candidates) == 1 else None
