"""Benchmark the installed 8B weights on the exact same public inputs, using limited VRAM."""

import json
import shlex
import subprocess
import tempfile
import threading

from disclosures.infer import INSTALL, PYTHON, SSH, WORKER, data_bytes, documents
from growth.design import load
from ingest import sha, write_json
from reconcile import checked
from surprise import OUT, digest, now
from surprise.cloud import PROMPT, benchmark_rows

LOCAL = OUT / "qwen8b.json"
LARGE = "Qwen3-VL-8B-Instruct"
DEST = '"$HOME/ashare_quant_announcements/v5"'
GUARD = """    for attempt in range(41):
        samples = []
        for _ in range(3):
            samples.append(int(subprocess.check_output(
                ["nvidia-smi", "--id=0", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True).strip()))
            time.sleep(1)
        before = free()
        if sum(samples) <= 105 and before >= MIN_FREE_MB:
            break
        if attempt == 40:
            raise SystemExit("GPU busy, deferred before loading weights")
        if attempt % 5 == 0:
            print("Waiting for idle GPU", before, sum(samples)//3, file=sys.stderr, flush=True)
        time.sleep(25)
    memory = dict(re.findall(r"^(MemAvailable):\\s+([0-9]+)", Path("/proc/meminfo").read_text(), re.M))
    if int(memory.get("MemAvailable", 0)) < 12 * 1024 * 1024:
        raise SystemExit("insufficient host RAM, deferred")
"""


def program():
    checked(sha(WORKER) == PROMPT, "第四阶段推理源文件已变更")
    source = WORKER.read_text()
    for old, new in [
        ("Qwen3-VL-4B-Instruct", LARGE),
        ("MAX_ALLOC_MB = 11264", "MAX_ALLOC_MB = 12800"),
        ("MIN_FREE_MB = 15872", "MIN_FREE_MB = 18000"),
        ("len(files) != 7", "len(files) != 9"),
        ("    import torch\n", GUARD + "    import torch\n"),
        (
            'device_map={"": "cuda:0"},',
            'device_map="auto",\n        max_memory={0:"10800MiB", "cpu":"11GiB"},',
        ),
        (
            '"limit_mib": MAX_ALLOC_MB,',
            '"limit_mib": MAX_ALLOC_MB,\n                "placement": {k: str(v) for k,v in model.hf_device_map.items()},',
        ),
    ]:
        checked(source.count(old) == 1, "推理程序版本不符")
        source = source.replace(old, new)
    tail = source.index("    print(\n        json.dumps(")
    receipt = source[tail : source.index("if __name__", tail)]
    receipt = receipt.replace(
        "hashlib.sha256(payload)",
        'hashlib.sha256(json.dumps([req],ensure_ascii=False,separators=(",",":")).encode())',
    )
    receipt = receipt.replace(
        '"answers": results,', '"answers": [results[-1]],'
    ).replace("        )\n    )", "        ),flush=True\n    )")
    import textwrap

    source = (
        source[:tail]
        + "            torch.cuda.empty_cache()\n"
        + textwrap.indent(receipt, "        ")
        + source[source.index("if __name__", tail) :]
    )
    compile(source, "local_benchmark.py", "exec")
    return source.encode()


def check(docs, result):
    checked(
        result["worker_sha256"] == digest(program())
        and result["input_sha256"] == digest(data_bytes(docs))
        and result["model"] == LARGE
        and "5090" in result["device"]
        and not result["sampling"]
        and result["dtype"] == "bfloat16"
        and 0
        < result["allocated_mib"]
        <= result["reserved_mib"]
        <= result["limit_mib"]
        == 12800
        and result["free_before_mib"] >= 18000
        and len(result["files"]) == 9
        and [r["id"] for r in result["answers"]] == [d["id"] for d in docs]
        and all(
            1 <= r["tokens"] <= 224 and 1 <= r["input_tokens"] <= 6500
            for r in result["answers"]
        ),
        "本地 8B 模型回执无效",
    )
    return result


def checkpoint(doc):
    return OUT / "gpu" / digest(program()) / (doc["id"] + ".json")


def read_one(doc):
    path = checkpoint(doc)
    stored = load(path)
    checked(
        digest(json.dumps(stored["data"], sort_keys=True, ensure_ascii=False).encode())
        == stored["sha"],
        "分段回执摘要不符",
    )
    return check([doc], stored["data"])


def stream(docs, command):
    with tempfile.TemporaryFile() as src:
        src.write(data_bytes(docs))
        src.seek(0)
        with subprocess.Popen(
            [*SSH, command], stdin=src, stdout=subprocess.PIPE
        ) as proc:
            timer = threading.Timer(7200, proc.kill)
            timer.start()
            try:
                for doc in docs:
                    line = proc.stdout.readline(65536)
                    if not line:
                        break
                    result = check([doc], json.loads(line))
                    result["finished"] = now()
                    sig = digest(
                        json.dumps(result, sort_keys=True, ensure_ascii=False).encode()
                    )
                    write_json(checkpoint(doc), {"data": result, "sha": sig})
                checked(
                    proc.wait() == 0 and all(checkpoint(r).is_file() for r in docs),
                    "本地推理尚未完成，下次从分段回执恢复",
                )
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.terminate()


def infer():
    docs = list(documents(benchmark_rows()))
    if LOCAL.exists():
        return check(docs, load(LOCAL))
    pending = [doc for doc in docs if not checkpoint(doc).exists()]
    if pending:
        raw = program()
        key = digest(raw)
        installer = INSTALL.replace('/"v1"', '/"v5"')
        checked('/"v1"' not in installer and '/"v5"' in installer, "部署路径不正确")
        token = subprocess.check_output(
            [*SSH, "python3 -I -B -c " + shlex.quote(installer) + " " + key],
            input=raw,
            timeout=50,
        )
        checked(token.decode().strip() == key, "部署摘要不一致")
        command = f"cd {DEST} && {PYTHON} -I -B worker-{key}.py"
        stream(pending, command)
    parts = [read_one(doc) for doc in docs]
    checked(
        all(
            all(
                r[k] == parts[0][k]
                for k in ("files", "versions", "model", "worker_sha256", "placement")
            )
            for r in parts
        ),
        "推理环境在分段期间变动",
    )
    result = {
        **parts[0],
        "input_sha256": digest(data_bytes(docs)),
        "answers": [r["answers"][0] for r in parts],
        "chunks": [sha(checkpoint(d)) for d in docs],
        "finished": max(r["finished"] for r in parts),
        "free_before_mib": min(r["free_before_mib"] for r in parts),
        "reserved_mib": max(r["reserved_mib"] for r in parts),
        "allocated_mib": max(r["allocated_mib"] for r in parts),
    }
    check(docs, result)
    write_json(LOCAL, result)
    write_json(OUT / "sessions" / (sha(LOCAL) + ".json"), result)
    return result


if __name__ == "__main__":
    r = infer()
    print(r["model"], len(r["answers"]), r["reserved_mib"], "MiB")
