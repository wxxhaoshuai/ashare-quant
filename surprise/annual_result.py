"""Read current-year parent profit from the original annual summary, never from later-year comparisons."""

import re
from decimal import Decimal

from disclosures.infer import clean
from surprise import MONEY, ROOT, cents
from surprise.archive import RAW
from surprise.database import add_page, insert, query
from surprise.events import compare
from surprise.paper_check import text_pages
from surprise.pdf_guard import UnreadablePDF
from surprise.pdfs import original
from surprise.statements import selected, statement_pages, summary_title

UNIT = r"百万元|千元|万元|亿元|元"
ACCOUNT = r"归属(?:于)?(?:(?:上市公司|本公司|本行|母公司)(?:普通股)?股东|母公司所有者)(?:的)?净利润"
MONEY_TOKEN = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,15})(?:\.[0-9]{1,6})?"
LABEL = rf"^(?P<subject>{ACCOUNT})\s*(?:\(\s*(?:人民币)?(?P<unit>{UNIT})\s*\))?\s*"
ROW = re.compile(
    rf"{LABEL}(?P<n>(?:[-−‐]?\s*{MONEY_TOKEN}|\(\s*{MONEY_TOKEN}\s*\)))\s+(?=[(−‐0-9-])"
)
U = re.compile(rf"单位[:为]?(?:人民币)?({UNIT})(?!股)")


def match_amount(lines, next_page=(), year=None):
    # Narrow printed cells can wrap in the middle of a thousands group
    # or at the decimal point. Never join two independent valid numbers.
    row = "\n".join(lines)
    row = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", row)
    # Some tables print the amount before the last part of a wrapped label.
    # Only consecutive lines that complete the exact account name may join.
    lead = re.match(r"(归属[\u4e00-\u9fff]+)\s+([-−‐(\d][^\n]*)", row)
    if lead and not re.fullmatch(ACCOUNT, lead[1]):
        index = next((i for i, s in enumerate(lines) if re.search(r"\d", s)), None)
        if index is None:
            return None
        rest = lines[index + 1 :]
        if lead.end() == len(row) and next_page:
            j = 0
            if re.search(rf"{year}年(?:年度|度)?报告摘要$", clean(next_page[0])):
                j = 2 if len(next_page) > 1 and next_page[1].isdigit() else 1
            rest = next_page[j:]
        for n in (1, 2, 3):
            suffix = clean("".join(rest[:n]))
            if suffix and re.fullmatch(ACCOUNT, lead[1] + suffix):
                row = lead[1] + suffix + " " + lead[2]
                break
    split = re.match(
        rf"{LABEL}(?P<sign>[-−‐]?\s*)(?P<a>[\d,.]+)\n(?P<b>[\d,.]+)(?=\s)",
        row,
    )
    if split:
        a, b = split["a"], split["b"]
        if not re.fullmatch(MONEY_TOKEN, a) or b.startswith((".", ",")):
            if not re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+\.[0-9]{2}", a + b):
                return None
            row = row[: split.start("a")] + a + b + row[split.end("b") :]
    return ROW.search(row)


def read_annual(lines, year, page, previous=(), following=()):
    """Require the printed years or an explicit annual current-vs-prior table."""
    header = re.compile(
        rf"{year}年(?:末|度)?{year - 1}年(?:末|度)?.{{0,64}}?{year - 2}年"
        r"|近[三3]年主要会计数据和财务指标.{0,90}?本报告期上年同期本报告期比上年同期增减"
    )
    for i, line in enumerate(lines):
        if not clean(line).startswith("归"):
            continue
        preceding = [*previous, *lines[:i]][-110:]
        before = clean("".join(preceding))
        hd = list(header.finditer(before))
        if not hd:
            continue
        headings = re.findall(
            r"按(国际财务报告准则|中国企业会计准则|中国会计准则|企业会计准则)编制的(?:20\d\d年(?:本公司|本集团)?)?主要(?:会计|财务)数据",
            before[max(0, hd[-1].start() - 180) : hd[-1].start()],
        )
        standard = headings[-1] if headings else None
        if standard == "国际财务报告准则":
            continue
        prefix = before[hd[-1].start() :]
        if len(prefix) > 950 or re.search(
            "分季度|第一季度|第1季度|扣除非经常性|季度主要|美元|港币", prefix
        ):
            continue
        m = match_amount(
            lines[i : i + 23], following if i + 23 >= len(lines) else (), year
        )
        if not m:
            continue
        units = []
        for text in map(clean, preceding):
            if text in MONEY:
                units.append(text)
            elif re.fullmatch(rf"(?:人民币(?:{UNIT})(?:\(%\))?){{2,8}}", text):
                printed = set(re.findall(rf"人民币({UNIT})", text))
                units.append(printed.pop() if len(printed) == 1 else None)
            else:
                units.extend(U.findall(text))
        unit = m["unit"] or (units[-1] if units else None)
        if unit is None or (units and unit != units[-1]):
            continue
        text = clean(m["n"]).replace("−", "-").replace("‐", "-").replace(",", "")
        if text.startswith("("):
            text = "-" + text[1:-1]
        profit = cents(text, unit)
        if Decimal(text) * MONEY[unit] * 100 != profit:
            continue
        decimals = max(0, -Decimal(text).as_tuple().exponent)
        radius = int(Decimal(50 * MONEY[unit]) / (10**decimals))
        yield {
            "profit": profit,
            "page": page,
            "amount": text,
            "unit": unit,
            "radius": radius,
            "fragment": " ".join(m[0].split()),
            "standard": standard,
        }


def parse_annual(pages_, code, period):
    if not summary_title(pages_, code, period):
        return None
    year = int(period[:4])
    found = [
        x
        for i, p in enumerate(pages_, 1)
        for x in read_annual(
            p,
            year,
            i,
            pages_[i - 2] if i > 1 else [],
            pages_[i] if i < len(pages_) else [],
        )
    ]
    # Some insurers report both parent and parent common shareholders.
    # Preserve the parent row only when the two printed amounts agree.
    if (
        len(found) == 2
        and sum("普通股" in x["fragment"] for x in found) == 1
        and all(
            found[0][k] == found[1][k] for k in ("page", "profit", "unit", "radius")
        )
    ):
        return next(x for x in found if "普通股" not in x["fragment"])
    if len(found) != 1:
        return None
    return found[0]


def measure(r, fact, evidence):
    if evidence is None:
        return "原文待核"
    if not fact or not fact["known_day"]:
        return "财务表缺失"
    if r["date"] != fact["date"]:
        return "日期不同"
    delta = abs(fact["low"] - evidence["profit"])
    return (
        "金额相同"
        if not delta
        else "展示精度内"
        if delta <= evidence["radius"]
        else "金额不同"
    )


def originals(db):
    """Run after event definitions are complete. Metadata can be loaded without PDF files."""
    if not any((RAW / "statements").glob("*/complete.json")):
        return
    for meta, _ in statement_pages():
        add_page(db, meta)
    facts = {
        (r["code"], r["period"]): r
        for r in query(db, "SELECT * FROM financial WHERE kind='actual'")
    }
    for row in selected():
        doc = original(row)
        item = {k: v for k, v in row.items() if k != "kind"}
        item.update(state="仅目录")
        fact = facts.get((row["code"], row["period"]))
        if fact:
            item.update(feed_profit=fact["low"], feed_day=fact["date"])
        if doc:
            path, ref = doc
            item.update(
                file=str(path.relative_to(ROOT)),
                sha=ref["sha256"],
                observed=ref["observed"],
            )
            try:
                evidence = parse_annual(
                    text_pages(path, 64), row["code"], row["period"]
                )
                item.update(evidence or {})
                item["state"] = measure(row, fact, evidence)
            except UnreadablePDF:
                item["state"] = "原件结构异常"
        insert(db, "annual_summaries", item)
    db.commit()


def compare_originals(db):
    originals(db)
    result = {
        "panel": 0,
        "linked": 0,
        "read": 0,
        "equal": 0,
        "rounded": 0,
        "changed": 0,
        "date_mismatch": 0,
        "in_range": 0,
        "rounding_boundary": 0,
        "out_range": 0,
        "different_conclusion": 0,
        "above": 0,
        "high_confirmed": 0,
        "high_seen": 0,
    }
    for item in query(
        db,
        """SELECT e.direction,e.expected,e.low,e.high,e.date AS first_day,s.id,s.profit,s.radius,s.state,s.date,
        final.direction AS subsequent
        FROM events e LEFT JOIN annual_summaries s ON s.code=e.code AND s.period=e.period
        LEFT JOIN settlements final ON final.event_key=e.key
        WHERE e.mode='analyst' AND e.eligible AND e.member ORDER BY e.date,e.id""",
    ):
        result["panel"] += 1
        above = item["direction"] == "above"
        result["above"] += int(above)
        if not item["id"]:
            continue
        result["linked"] += 1
        if item["profit"] is None or item["date"] <= item["first_day"]:
            continue
        result["read"] += 1
        for key, state in (
            ("equal", "金额相同"),
            ("rounded", "展示精度内"),
            ("changed", "金额不同"),
            ("date_mismatch", "日期不同"),
        ):
            if item["state"] == state:
                result[key] += 1
        x = item["profit"]
        margin = item["radius"]
        low, high = x - margin, x + margin
        direction, _ = compare(low, high, item["expected"])
        if item["low"] <= low and high <= item["high"]:
            result["in_range"] += 1
        elif high < item["low"] or low > item["high"]:
            result["out_range"] += 1
        else:
            result["rounding_boundary"] += 1
        if item["subsequent"] and direction not in (
            "mixed",
            "unknown",
            item["subsequent"],
        ):
            result["different_conclusion"] += 1
        if above:
            result["high_seen"] += 1
            result["high_confirmed"] += int(direction == "above")
    return result
