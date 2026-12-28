"""Independent PDF text and amount evidence for the announcement archive. Never sees predictions."""

import gzip
import json
import re
from importlib.metadata import version
from pathlib import Path

from pdfminer.pdfexceptions import PDFException

from disclosures import HOME as V4
from disclosures.evidence import (
    ACCOUNT,
    AMOUNT,
    REVISION,
    amount,
    identity,
    narrative,
    table_cell,
)
from disclosures.infer import clean
from ingest import sha
from reconcile import checked
from surprise import STORE, cents, fingerprint, flash
from surprise.archive import save_blob
from surprise.pdf_guard import open_pdf
from surprise.pdfs import original
from surprise.sources import targets, title_period

EXTENDED = re.compile(
    rf"(?P<subject>{ACCOUNT}|归属于本公司股东的净利润)"
    rf"(?:预计|预期)?(?:在)?(?P<cell>{AMOUNT.pattern})(?:之间|左右|\(人民币,下同\))?(?=[。,;、]|$)"
)


def explicit(first, expected):
    """Only direct, dated CNY statements, excluding previous periods or non-GAAP measures."""
    if not expected:
        return None
    matches = []
    year = expected[:4]
    season = {
        "12-31": "年度|度|全年|(?=预计|实现|归属)",
        "09-30": "前三季度|前3季度",
        "06-30": "半年度|上半年",
        "03-31": "第一季度|一季度",
    }.get(expected[-5:])
    if not season:
        return None
    first = first.replace("人民币(下同)", "人民币")
    # Accept a range of months only when it starts in January and names the target year.
    season += rf"|0?1(?:月)?[-—~–至]+0?{int(expected[5:7])}月"
    for m in EXTENDED.finditer(first):
        context = re.split("[。;]", first[: m.start()])[-1][-78:]
        context = re.sub(
            "与上年同期(?:\\(法定披露数据\\))?相比,将(?:实现扭亏为盈|出现亏损),实现$",
            "本期实现",
            context,
        )
        dated = re.search(year + r"年(?:" + season + ")", context)
        alias = re.search(
            year + r"年(?:" + season + r")\(以下简称[“「]?本期[”」]?\)",
            first[: m.start()],
        )
        if (
            not dated
            and "本期实现" in context
            and (from_range(first) == expected or alias)
        ):
            dated = True
        if not dated or re.search(
            "扣除|扣非|上年同期|上年度|调整前|修正|更正|上期|港币|国际财务|香港财务|调整后|经调整|非经常性|影响约|非经营|变动额|利润增幅",
            context,
        ):
            continue
        account = m["subject"]
        if account == "归属于本公司股东的净利润":
            if "中国企业会计准则" not in context and "本期实现" not in context:
                continue
            account = "归属于上市公司股东的净利润"
        result = amount(m["cell"], account)
        if result:
            matches.append(result)
    if matches and len({(r["unit"], r["low"], r["high"]) for r in matches}) == 1:
        return {**matches[0], "layout": "带报告期正文"}
    return None


def from_range(first):
    windows = re.findall(
        r"(20\d{2})年0?1月0?1日(?:至|到|[-~—–]+)(?:同年|(?:(20\d{2})年)?)"
        r"(0?[369]|12)月(30|31)日",
        first[:1150],
    )
    values = {
        y + "-" + m.zfill(2) + "-" + d
        for y, end, m, d in windows
        if (not end or y == end)
        and m.zfill(2) + "-" + d in {"03-31", "06-30", "09-30", "12-31"}
    }
    return next(iter(values)) if len(values) == 1 else None


def document_identity(first):
    doc = identity(first)
    head = first[:220]
    if not doc["code"]:
        candidate = re.search(
            r"(?:证券代码\(A/H\):|A股代码:|证券代码)([036]\d{5})(?!\d)", head
        )
        if candidate:
            doc["code"] = candidate[1]
    dated = from_range(first)
    if (
        doc["kind"] == "other"
        and dated
        and re.search("本期业绩预告情况|业绩预告期间", first[:650])
        and not re.search("修订|更正|说明公告|快报|监管|核查|回复", first[:650])
    ):
        doc["kind"] = "forecast"
        doc["period"] = dated
    if doc["kind"] == "forecast":
        if REVISION.search(first[:180]):
            doc["kind"] = "correction"
        # "2020年度第一季度" is Q1, not the full year. Require the text of the quarter
        # itself or a consistent January-to-quarter-end span, never the catalogue's amount.
        quarter = re.search(
            r"20\d\d年度(?:第一季度|一季度|前三季度|前3季度|中期|半年度|上半年)", head
        )
        if quarter:
            doc["period"] = title_period(quarter[0])
        if dated and doc["period"] and dated != doc["period"]:
            doc["period"] = None
        elif not doc["period"]:
            doc["period"] = dated
    return doc


def named_span(value, expected):
    """A heading with an explicit season outranks any unqualified '本报告期'."""
    year, month = expected[:4], int(expected[5:7])
    if from_range(value) == expected:
        return True
    if re.search(rf"{year}年0?1月?(?:[-~—–]+|至)0?{month}月", value):
        return True
    digits = re.sub("[^0-9]", "", value)
    return digits == year + "0101" + expected.replace("-", "")


def cumulative_table(table, first, expected):
    """Read only one explicitly cumulative current-period column, never the adjacent prior year."""
    cells = flash.compact([[clean(v or "") for v in row] for row in table.extract()])
    if not cells or len(cells) < 2:
        return None
    hits = []
    for i, head in enumerate(cells):
        if len(head) < 3 or head[0] != "项目":
            continue
        stop = next((j for j, s in enumerate(head) if s.startswith("上年同期")), 0)
        if (
            not stop
            and len(head) == 3
            and named_span(head[2], str(int(expected[:4]) - 1) + expected[4:])
        ):
            stop = 2
        if stop < 2 or any(head[2:stop]):
            continue
        current = head[1]
        if current == "本会计年度":
            if not expected.endswith("12-31") or from_range(first) != expected:
                continue
        elif current != "本报告期" and not named_span(current, expected):
            continue
        unit = re.search(
            r"单位:(?:人民币)?(万[元]|亿元)(?:上年同期){0,2}项目" + re.escape(current),
            first,
        )
        for j, row in enumerate(cells[i + 1 :], i + 1):
            if row[0] == "项目":
                break
            account = re.sub("^归属(?!于)", "归属于", row[0])
            row_unit = re.search(r"\((?:人民币)?(万元|亿元)\)$", account)
            if row_unit:
                if unit and row_unit[1] != unit[1]:
                    continue
                account = account[: row_unit.start()]
            if not re.fullmatch(ACCOUNT, account):
                continue
            cell = "".join(row[1:stop])
            if (
                re.match(r"(?:比|较|与)?上年同期", cell)
                and "%" in cell
                and j + 1 < len(cells)
                and not cells[j + 1][0]
                and len(cells[j + 1]) == len(row)
            ):
                cell = "".join(cells[j + 1][1:stop])
            for side in ("盈利:", "亏损:"):
                if cell.startswith(side) and cell.count(side) == 2:
                    cell = side + cell[len(side) :].replace(side, "")
            if cell.startswith("盈利:"):
                cell = cell.replace("--人民币", "至人民币")
            value = amount(
                cell, account, row_unit[1] if row_unit else unit[1] if unit else None
            )
            if value:
                hits.append(value)
    return hits[0] if len(hits) == 1 else None


def locate(page, first, ident, continuation=""):
    expected = ident.get("period")
    if ident["kind"] != "forecast" or not expected:
        return None
    cells, dated_cells = [], []
    for table in page.find_tables():
        try:
            header = flash.compact(
                [[clean(s or "") for s in row] for row in table.extract()]
            )
            if not header:
                continue
            header = header[0]
            direct = len(header) >= 3 and named_span(header[1], expected)
            hit = table_cell(page, table, first, expected) or cumulative_table(
                table, first, expected
            )
        except (ValueError, IndexError, TypeError):
            return None
        if hit:
            group = dated_cells if direct else cells
            group.append(
                {
                    **hit,
                    "layout": "表格",
                    "column": header[1] if len(header) > 1 else header[0],
                }
            )
    if dated_cells:
        cells = dated_cells
    if len(cells) > 1:
        return None
    # A monetary range sometimes crosses a PDF page boundary after the first unit.
    joined = first
    if re.search(r"(?:亿元|万元)$", first) and re.match(
        r"^(?:到|至|[-~—–])", continuation
    ):
        joined += continuation[:100]
    txt = explicit(joined, expected)
    base = narrative(joined, expected)
    choices = cells + [r for r in [txt, base] if r]
    if (
        len(
            {(cents(x["low"], x["unit"]), cents(x["high"], x["unit"])) for x in choices}
        )
        > 1
    ):
        return None
    if not choices:
        return None
    result = choices[0]
    if joined != first and result.get("point"):
        return None
    if (
        result.get("cell") not in first
        and result.get("layout") != "表格"
        and joined != first
    ):
        result["through_page"] = 2
    return result


def extract(pdf):
    with open_pdf(pdf) as book:
        total = len(book.pages)
        if total > 150 or total < 1:
            return {
                "pages": [],
                "total": total,
                "identity": {},
                "evidence": None,
                "problem": "页数异常",
            }
        pages = []
        for page in book.pages[:8]:
            text = page.extract_text() or ""
            pages.append("\n".join(clean(s) for s in text.splitlines() if clean(s)))
        first = clean(pages[0])
        ident = document_identity(first)
        reason = (
            "文本过短" if len(first) < 80 else "未读取全部页" if total > 8 else None
        )
        ref = None
        if "业绩快报" in first[:200] and ident["kind"] == "other":
            ident.update(flash.identity(first))
            if not reason:
                ref = flash.read(book.pages[0], first, ident)
        elif not reason:
            ref = locate(
                book.pages[0], first, ident, clean(pages[1]) if len(pages) > 1 else ""
            )
        return {
            "pages": pages,
            "total": total,
            "identity": ident,
            "evidence": ref,
            "problem": reason,
        }


def engine_sha():
    return fingerprint(
        [
            sha(Path(__file__)),
            sha(Path(flash.__file__)),
            sha(Path(__file__).with_name("pdf_guard.py")),
            sha(Path(__file__).with_name("sources.py")),
            sha(V4 / "evidence.py"),
            sha(V4 / "infer.py"),
            version("pdfplumber"),
            version("pdfminer.six"),
        ]
    )


def cached(pdf, info, engine, recheck=False):
    key = info["sha256"]
    p = STORE / "text" / engine / (key + ".json.gz")

    def make():
        try:
            result = extract(pdf)
        except (PDFException, ValueError, OverflowError, RecursionError):
            result = {
                "pages": [],
                "total": 0,
                "identity": {},
                "evidence": None,
                "problem": "PDF 解析失败",
            }
        result.update(sha256=key, engine=engine)
        return {**result, "checksum": fingerprint(result)}

    if p.is_file():
        item = json.loads(gzip.decompress(p.read_bytes()))
        checked(
            item["sha256"] == key
            and item["engine"] == engine
            and item["checksum"]
            == fingerprint({k: v for k, v in item.items() if k != "checksum"}),
            "已缓存的公告文本被改动",
        )
        if recheck:
            checked(item == make(), "原文提取不可复现")
        return item
    result = make()
    save_blob(
        gzip.compress(
            json.dumps(result, ensure_ascii=False, sort_keys=True).encode(), mtime=0
        ),
        p,
    )
    return result


def evidence_state(doc, content, fact):
    if not content:
        return "待下载"
    if content.get("problem"):
        return content["problem"]
    ident = content.get("identity") or {}
    if doc["kind"].endswith("correction"):
        return "修正单列"
    if doc["kind"] == "other":
        return "非预告对照"
    if doc["kind"] == "flash" and flash.indirect(doc.get("title", "")):
        return "主体待核"
    if doc["kind"] not in ("forecast", "flash") or doc["kind"] != ident.get("kind"):
        return "类型待核"
    if ident.get("code") != doc["code"] or ident.get("period") != doc["period"]:
        return "代码或报告期待核"
    evidence = content.get("evidence")
    if not evidence:
        return "未定位金额"
    if not fact or not fact.get("available"):
        return "缺少财务对照"
    if any(cents(evidence[k], evidence["unit"]) != fact[k] for k in ("low", "high")):
        return "金额冲突"
    return "双源相符"


def prepare(all_files=False, recheck=False):
    from collections import Counter

    from surprise.sources import catalogue

    engine = engine_sha()
    stats = Counter()
    pairs = ((doc, None) for doc in catalogue()) if all_files else targets()
    for doc, fact in pairs:
        src = original(doc)
        if not src:
            continue
        item = cached(*src, engine, recheck=recheck)
        if all_files:
            stats[
                item.get("problem") or ("已定位" if item["evidence"] else "已提取文字")
            ] += 1
        else:
            stats[evidence_state(doc, item, fact)] += 1
        if stats.total() % 200 == 0:
            print(stats.total(), dict(stats), flush=True)
    print(stats.total(), dict(stats), flush=True)


if __name__ == "__main__":
    prepare()
