"""Run the installed phase-4 model on fixed annual cohorts. No broker or profit labels sent."""

import subprocess
import time

from disclosures.infer import REPLY, SSH, call, confirm
from growth.design import load
from ingest import sha, write_json
from reconcile import checked
from surprise import OUT, fingerprint
from surprise.archive import partitions
from surprise.brokers import extra_cases, past_cases
from surprise.extract import cached, engine_sha
from surprise.pdfs import original
from surprise.sources import targets

FULLYEAR = OUT / "annual"
EARLIER = OUT / "earlier"
EARLIER_PIN = "0965f933df3a008d56668abdd0a49a833d42875263ab7180967b62388a49e81f"
PIN = "c57f2fc082995d2e6cb16f9bc5bd9939ad7f7c4c7a9926ccb5b8d4d41d7dfccd"


def cohort(earlier=False):
    keys = {r["id"]: r for r, f in targets() if r["period"].endswith("-12-31")}
    engine = engine_sha()
    items = []
    for case in past_cases() if earlier else extra_cases():
        row = keys[case["id"]]
        checked(
            all(row[k] == case[k] for k in ("code", "period", "date")), "预告标识变更"
        )
        raw = original(row)
        checked(raw, "年度样本尚未归档")
        data = cached(*raw, engine)
        pages = data["pages"]
        body = "\n".join(f"〔第{i + 1}页〕\n{text}" for i, text in enumerate(pages[:4]))
        checked(data["total"] <= 4 and 80 <= len(body) <= 6500, "年度文本需人工核实")
        items.append(
            {
                "id": row["id"],
                "pages": pages,
                "sha256": data["sha256"],
                "truncated": False,
                "body": body,
            }
        )
    checked(
        fingerprint([(r["id"], r["sha256"]) for r in items])
        == (EARLIER_PIN if earlier else PIN),
        "年度原件清单有变动",
    )
    return items


def wait_device():
    command = "nvidia-smi --id=0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits"
    idle = 0
    for _ in range(65):
        metrics = subprocess.check_output([*SSH, command], timeout=25, text=True)
        free, load_pct = map(int, metrics.strip().split(","))
        idle = idle + 1 if free >= 15872 and load_pct <= 35 else 0
        if idle >= 2:
            return
        time.sleep(2 if idle else 20)
    raise RuntimeError("5090 暂忙，保留已完成的批次")


def runs(online=False, earlier=False):
    baseline = load(REPLY)
    for i, batch in enumerate(partitions(cohort(earlier), 28)):
        path = (EARLIER if earlier else FULLYEAR) / f"part-{i + 1}.json"
        if not path.is_file():
            if not online:
                continue
            wait_device()
            result = call(batch, deploy=False)
            write_json(path, result)
            write_json(OUT / "sessions" / (sha(path) + ".json"), result)
        result = load(path)
        confirm(batch, result)
        checked(
            result["files"] == baseline["files"]
            and result["free_before_mib"] >= 15872
            and result["limit_mib"] == 11264
            and result["dtype"] == "bfloat16"
            and sha(OUT / "sessions" / (sha(path) + ".json")) == sha(path),
            "年度本地回执校验失败",
        )
        yield batch, result, sha(path)


def infer(earlier=False):
    for docs, r, _ in runs(True, earlier):
        print(r["model"], len(docs), "份年度公告完成", flush=True)
