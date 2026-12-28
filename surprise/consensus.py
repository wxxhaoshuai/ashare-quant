"""Conservative extraction of explicit fiscal forecasts from dated broker PDFs."""

import gzip
import json
import re
from importlib.metadata import version
from pathlib import Path

from pdfminer.pdfexceptions import PDFException

from disclosures.infer import clean
from growth.design import load
from ingest import sha
from reconcile import checked
from surprise import STORE, cents, fingerprint
from surprise.archive import RAW, save_blob
from surprise.brokers import BROKERS, REVIEW, extra_cases, panel, paper_url
from surprise.pdf_guard import UnreadablePDF, open_pdf

NUM = r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,7})(?:\.[0-9]{1,4})?"
SUBJECT = (
    r"归(?:母(?:公司)?|属(?:于)?(?:母公司|上市公司)(?:股东|所有者)?)(?:的)?净利(?:润)?"
)
LABEL = re.compile(SUBJECT + r"(?:\((?P<unit>百万元|人民币百万|亿元)\))?$")
UNIT = re.compile(
    r"单位:?[\(]*(?:人民币)?百万元|利润表\(百万元\)|科目\(百万元\)|[(]人民币百万元[)]"
)


def decimal_value(token):
    token = token.replace("−", "-").replace("‐", "-")
    if token.startswith("(") and token.endswith(")"):
        token = "-" + token[1:-1]
    if not re.fullmatch(NUM, token):
        return None
    return token.replace(",", "")


def table(page, year, number):
    words = page.extract_words(x_tolerance=1.3, y_tolerance=2)
    words = [
        {
            "s": clean(v["text"]),
            "x": (v["x0"] + v["x1"]) / 2,
            "y": (v["top"] + v["bottom"]) / 2,
            "left": v["x0"],
            "right": v["x1"],
        }
        for v in words
    ]
    groups = []
    for w in words:
        if w["s"].upper() not in {str(year) + "E", str(year) + "F"}:
            continue
        nxt = []
        for i in [1, 2]:
            expected = str(year + i) + w["s"][-1]
            matches = [
                v
                for v in words
                if abs(v["y"] - w["y"]) < 3
                and v["s"] == expected
                and w["x"] + i * 18 < v["x"] < w["x"] + i * 115
            ]
            if len(matches) != 1:
                break
            nxt.append(matches[0])
        if len(nxt) == 2:
            dist = nxt[0]["x"] - w["x"]
            if 0.75 < (nxt[1]["x"] - nxt[0]["x"]) / dist < 1.25:
                groups.append(([w, *nxt], dist))
    for hdr, dist in groups:
        first = hdr[0]
        max_y = first["y"] + 310
        for h, _ in groups:
            if abs(h[0]["x"] - first["x"]) < dist and h[0]["y"] > first["y"] + 4:
                max_y = min(max_y, h[0]["y"] - 3)
        right = hdr[-1]["right"] + dist * 0.4
        left = max(0, first["x"] - dist * 3 - 150)
        context = "".join(
            v["s"]
            for v in words
            if left < v["x"] < right and first["y"] - 55 <= v["y"] < first["y"] + 6
        )
        for candidate in words:
            if (
                not first["y"] + 4 < candidate["y"] < max_y
                or abs(candidate["x"] - first["x"]) > dist * 0.35
            ):
                continue
            val = decimal_value(candidate["s"])
            if val is None:
                continue
            line = sorted(
                [
                    v
                    for v in words
                    if left < v["x"] < right and abs(v["y"] - candidate["y"]) < 3
                ],
                key=lambda v: v["x"],
            )
            matches = [
                [
                    v
                    for v in line
                    if abs(v["x"] - h["x"]) < dist * 0.36
                    and decimal_value(v["s"]) is not None
                ]
                for h in hdr
            ]
            if not all(len(m) == 1 for m in matches):
                continue
            prefix = "".join(
                v["s"] for v in line if v["right"] <= candidate["left"] + 0.25
            )
            label = LABEL.search(prefix)
            if not label:
                # Historical columns between the subject and forecast must be numeric in full.
                current = list(
                    re.finditer(SUBJECT + r"(?:\((百万元|人民币百万|亿元)\))?", prefix)
                )
                if not current:
                    continue
                ref = current[-1]
                if not re.fullmatch(r"[-+0-9,().]+", prefix[ref.end() :]):
                    continue
                label = LABEL.fullmatch(ref[0])
            if not label or re.search(
                "扣非|扣除|调整后|增速|增长率|修正前|上次预测|原预测", prefix[-45:]
            ):
                continue
            unit = label["unit"]
            if not unit and UNIT.search(context):
                unit = "百万元"
            if not unit:
                continue
            if unit == "人民币百万":
                unit = "百万元"
            if any("." in z[0]["s"] and z[0]["s"].endswith(".") for z in matches):
                continue
            yield {
                "page": number,
                "unit": unit,
                "amount": val,
                "method": "年份列定位",
                "profit": cents(val, unit),
                "account": label[0][:18],
            }


def narrative(text, year, number):
    forecast = rf"(?:{year}|{str(year)[2:]})年?(?:[-—~至到](?:{year + 2}|{str(year + 2)[2:]})|[/、,](?:{year + 1}|{str(year + 1)[2:]})[/、,](?:{year + 2}|{str(year + 2)[2:]}))年"
    sep = r"(?:亿元)?[/、,]"
    pattern = rf"{forecast}(?:公司|预计|实现|的|可实现|分别实现|公司实现|预测|可|将|维持){{0,4}}{SUBJECT}(?:预测|分别|为|至|约|预计|亏损|达到|实现|有望){{0,5}}(?P<first>{NUM}){sep}{NUM}{sep}{NUM}亿元"
    for m in re.finditer(pattern, text):
        context = text[max(0, m.start() - 12) : m.start()]
        if re.match(
            r"(?:至|调至|提高到|下调至|上调至|调整为|变为|调增至|调减至)",
            text[m.end() :],
        ):
            # "上调 ... 81.6/110.9/139.3 亿元至 84.08/... 亿元". The
            # first triplet describes the superseded forecasts.
            continue
        if re.search(
            "原预计|前值|原预测|扣非|原为|此前|调整前|上次|原先|前期|修正前", context
        ):
            continue
        value = m["first"].replace(",", "")
        if "亏损" in m[0] and not value.startswith("-"):
            continue
        yield {
            "page": number,
            "unit": "亿元",
            "amount": value,
            "method": "明确年度正文",
            "profit": cents(value, "亿元"),
            "account": "归母净利润",
        }


def resolve(found):
    if not found:
        return {"reason": "未自动定位明确年度及归母金额"}
    preferred = min(
        found,
        key=lambda r: (
            r["method"] not in {"年份列定位", "年度表格逐行复核"},
            r["page"],
        ),
    )
    best = preferred["profit"]
    if any(
        (
            v["profit"] * best < 0
            or abs(v["profit"] - best) > max(abs(best) * 0.015, 1_000_000_00)
        )
        for v in found
    ):
        return {"reason": "不同页或表格与正文金额冲突"}
    return {**preferred, "reason": None}


def inspect(path, code, period):
    year = int(period[:4])
    found = []
    with open_pdf(path) as book:
        if not 1 <= len(book.pages) <= 100:
            return {"reason": "页数异常"}
        for i, p in enumerate(book.pages[:4], 1):
            text = clean(p.extract_text() or "")
            if i == 1 and code not in text.replace(".SH", "").replace(".SZ", ""):
                return {"reason": "首页未定位证券代码"}
            if f"{year}E" in text or f"{year}F" in text:
                found.extend(table(p, year, i))
            found.extend(narrative(text, year, i))
    return resolve(found)


def candidate(paper, code, period, recheck=False):
    path = BROKERS / (paper + ".pdf")
    proof = BROKERS / (paper + ".json")
    if not proof.is_file():
        return {"reason": "缺少原始研报"}
    data = load(proof)
    checked(
        sha(path) == data["sha256"] and paper_url(paper) == data["url"], "机构原件改变"
    )
    key = fingerprint(
        [
            data["sha256"],
            code,
            period,
            sha(Path(__file__)),
            sha(Path(__file__).with_name("pdf_guard.py")),
            version("pdfplumber"),
            version("pdfminer.six"),
        ]
    )
    file = STORE / "tables" / (key + ".json.gz")

    def compute():
        try:
            result = inspect(path, code, period)
        except UnreadablePDF as exc:
            result = {"reason": str(exc)}
        except (ValueError, PDFException, OverflowError, RecursionError, IndexError):
            result = {"reason": "PDF 解析异常"}
        result.update(key=key)
        return {**result, "hash": fingerprint(result)}

    if file.is_file():
        result = json.loads(gzip.decompress(file.read_bytes()))
        checked(
            result["key"] == key
            and result["hash"]
            == fingerprint({k: v for k, v in result.items() if k != "hash"}),
            "机构预测缓存异常",
        )
        if recheck:
            checked(result == compute(), "机构预测定位不可复现")
    else:
        result = compute()
        save_blob(
            gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0), file
        )
    return {**result, "sha": data["sha256"], "observed": data["observed"]}


def compare_reviews():
    from collections import Counter

    result = Counter()
    for paper, label in load(REVIEW).items():
        x = candidate(paper, label["issuer"], label["year"] + "-12-31")
        result["papers"] += 1
        if x.get("profit") is None:
            result["skipped"] += 1
            continue
        expected = cents(label["amount"], label["unit"])
        if expected is None or x["profit"] != expected:
            result["conflicts"] += 1
            print("复核不符", paper, x["profit"], expected, flush=True)
        else:
            result["aligned"] += 1
    return dict(result)


if __name__ == "__main__":
    from collections import Counter

    print("复核", compare_reviews(), flush=True)
    folder = next((RAW / "extension").iterdir())
    stats = Counter()
    for c in extra_cases():
        for row in panel(folder, c):
            found = candidate(row["infoCode"], c["code"], c["period"])
            stats[found["reason"] or found["method"]] += 1
    print("扩展", stats)
