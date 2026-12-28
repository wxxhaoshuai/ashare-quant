"""Small, fixed broker panel. Never use relative-year EPS columns from a rolling website."""

import re
from datetime import date, timedelta

from growth.design import load
from ingest import sha, write_json
from reconcile import checked
from surprise import HOME, STORE, day, digest, now
from surprise.archive import collect_pages, read_receipt, request, save_blob

PROTOCOL = HOME / "protocol.json"
BROKERS = STORE / "broker_pdf"
PROTOCOL_SHA = "68942151014ba2d992ce231cc5ab439cd884441ada46cb1ab2d6303faf808480"


def design():
    checked(sha(PROTOCOL) == PROTOCOL_SHA, "研究样本或预先确定的规则发生变化")
    return load(PROTOCOL)


def dates(event):
    d = date.fromisoformat(event["date"])
    rule = design()["broker"]
    return tuple(
        (d - timedelta(days=rule[k])).isoformat()
        for k in ("window_days", "minimum_age")
    )


def paper_url(paper):
    checked(re.fullmatch("AP[0-9]{14,19}", paper), "研报编号错误")
    return f"https://pdf.dfcfw.com/pdf/H3_{paper}_1.pdf"


def check_list(data, code, start, end):
    n = data["hits"]
    entries = data["data"] or []
    checked(
        type(n) is int
        and 0 <= n <= 1500
        and all(
            x["stockCode"] == code
            and start <= day(x["publishDate"][:10]) <= end
            and paper_url(x["infoCode"])
            for x in entries
        ),
        "研报列表超出日期或证券范围",
    )
    return entries, max(1, data["TotalPage"]), n


def select(target, rows):
    start, end = dates(target)
    eligible = {}
    for x in sorted(
        rows, key=lambda d: (d["publishDate"], d["infoCode"]), reverse=True
    ):
        if (
            not x.get("orgCode")
            or not x.get("orgName")
            or x["stockCode"] != target["code"]
        ):
            continue
        if not start <= day(x["publishDate"][:10]) <= end:
            continue
        if x["orgName"] in {v["orgName"] for v in eligible.values()}:
            continue
        eligible.setdefault(x["orgCode"], x)
        if len(eligible) == design()["broker"]["max_org"]:
            break
    return list(eligible.values())


def panel(folder, case):
    rows = [
        row
        for f in sorted(folder.glob(case["id"] + "-*.json"))
        for row in read_receipt(f)[1]["data"] or []
    ]
    return select(case, rows)


def collect_paper(paper):
    path = BROKERS / (paper + ".pdf")
    record = BROKERS / (paper + ".json")
    src = paper_url(paper)
    if not record.exists():
        raw = request("broker_pdf", {}, src)
        checked(
            raw.startswith(b"%PDF-") and b"%%EOF" in raw[-4096:], "研报不是完整 PDF"
        )
        save_blob(raw, path)
        write_json(record, {"url": src, "sha256": digest(raw), "observed": now()})
    info = load(record)
    checked(info["url"] == src and sha(path) == info["sha256"], "研报原件被改动")
    return info


EXTENSION = HOME / "extension.json"
EXTENSION_SHA = "9891bc533f12bf5f7fda53c73b3c0af957478274556c711ccdaaf6d92e5e0b6f"


def extra_cases():
    checked(sha(EXTENSION) == EXTENSION_SHA, "扩展样本变动")
    return load(EXTENSION)["cases"]


def extension(folder, start, end, codes):
    return research(folder, start, end, codes, extra_cases())


HISTORY = HOME / "history.json"
HISTORY_SHA = "6ebc628e30f24c826aeb3b2d5d288453fa6531d9e5ef3d5325390f2831ea47cf"


def past_cases():
    checked(sha(HISTORY) == HISTORY_SHA, "早期年度预告样本变化")
    return load(HISTORY)["cases"]


def history(folder, start, end, codes):
    selected = [c for c in past_cases() if start <= c["date"] <= end]
    checked(selected, "固定样本中没有这个披露区间的公告")
    return research(folder, start, end, codes, selected)


def research(folder, start, end, codes, cases=None):
    import shutil

    total = missing = 0
    volume = 0
    for case in cases if cases is not None else design()["cases"]:
        if not start <= case["date"] <= end:
            continue
        a, b = dates(case)
        code = case["code"]
        checked(re.fullmatch(r"[036]\d{5}", code), "固定样本代码错误")
        q = {
            "industryCode": "*",
            "pageSize": 100,
            "industry": "*",
            "rating": "*",
            "ratingchange": "*",
            "beginTime": a,
            "endTime": b,
            "fields": "",
            "qType": 0,
            "orgCode": "",
            "code": code,
            "rcode": "",
        }
        total += collect_pages(
            folder,
            case["id"],
            "research",
            q,
            lambda r, c=code, start=a, end=b: check_list(r, c, start, end),
            lambda x: x["infoCode"],
            "pageNo",
        )
        selected = panel(folder, case)
        for x in selected:
            try:
                checked(
                    volume < 560 * 1024**2
                    and shutil.disk_usage(STORE).free > 3 * 1024**3,
                    "研报下载达到体积限制",
                )
                collect_paper(x["infoCode"])
                volume += (BROKERS / (x["infoCode"] + ".pdf")).stat().st_size
            except FileNotFoundError:
                missing += 1
                print(x["infoCode"], "原件暂不可用", flush=True)
                if missing >= 20:
                    raise
        print(case["date"], code, len(selected), "家机构入选", flush=True)
    return total


REVIEW = HOME / "broker_review.json"
REVIEW_SHA = "6bf6c021bd95373073d9d36b5e35f238f7bf784d54d24388e43541c62686ec70"


def review(case, row, ref):
    """Recheck every source against a small, page-by-page review. Never extrapolate relative EPS."""
    import pdfplumber

    from disclosures.infer import clean
    from surprise import cents

    paper = row["infoCode"]
    path = BROKERS / (paper + ".pdf")
    record = load(BROKERS / (paper + ".json"))
    a, b = dates(case)
    checked(
        sha(path) == ref["sha256"] == record["sha256"]
        and record["url"] == paper_url(paper)
        and case["code"] == ref["issuer"] == row["stockCode"]
        and case["period"][:4] == ref["year"]
        and a <= day(row["publishDate"][:10]) <= b
        and paper[2:10] <= row["publishDate"][:10].replace("-", ""),
        "研报主体、日期、预测年度或文件校验不通过",
    )
    if ref["reason"]:
        checked(ref["amount"] is None and ref["unit"] is None, "冲突记录泄露金额")
        return None
    if ref["method"] != "图表复核":
        with pdfplumber.open(path) as doc:
            text = clean(doc.pages[ref["page"] - 1].extract_text() or "").replace(
                ",", ""
            )
        amt = ref["amount"]
        checked(
            re.search(ref["year"] + ("-" if ref["method"] == "正文" else "[EF]"), text)
            and (amt in text or (amt.startswith("-") and "(" + amt[1:] + ")" in text))
            and (
                ref["unit"] in text
                or (ref["unit"] == "百万元" and "人民币百万" in text)
            )
            and re.search(
                r"归母净利|归属[于]?母公司(?:股东|所有者)?的?净利|归母公司所有者的净利",
                text,
            ),
            f"{paper} 页码、年份、金额、单位或归母口径复核失败",
        )
    return cents(ref["amount"], ref["unit"])
