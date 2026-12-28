"""Optional, explicit benchmark against the same pinned public notices as the GPU baseline."""

import ast
import json
import os
import re
import subprocess
import tempfile
import time
from urllib import error, request

from disclosures.batch import groups
from disclosures.collect import collect
from disclosures.infer import WORKER, documents
from disclosures.validate import FIELDS
from growth.design import load
from ingest import sha, write_json
from reconcile import checked
from surprise import OUT, fingerprint, now
from surprise.credentials import api_key

FIXED = "53fca088377760a52b40cd0e851f65ce8f9d556d1f0fc1da68f7f0b956192f2d"
PROMPT = "5ed7432f2221fad8534738cb7ae76771987587e3d8db80d288bba65c662da743"
OPENAI = "https://api.openai.com/v1/responses"
MODELS = {"claude": "sonnet", "openai": "gpt-5.4-2026-03-05"}
MAX_OUTPUT = 1200
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": sorted(FIELDS),
    "properties": {k: {"type": ["string", "null"]} for k in sorted(FIELDS)},
}
SCHEMA["properties"]["kind"] = {
    "type": "string",
    "enum": ["forecast", "correction", "other"],
}


def benchmark_rows():
    rows = [r for entries, _ in groups().values() for r in entries]
    checked(
        len(rows) == 30
        and fingerprint([(r["id"], r["date"], collect(r)[1]["sha256"]) for r in rows])
        == FIXED,
        "云端仅允许已固定的 30 份公开 PDF",
    )
    return rows


def prompt(doc):
    checked(sha(WORKER) == PROMPT, "本地对照提示已变动")
    (system,) = [
        n.value.value
        for n in ast.walk(ast.parse(WORKER.read_text()))
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "system"
    ]
    checked(80 <= len(doc["body"]) <= 6500, "文本长度异常")
    return system, "以下是公告原文。\n" + doc["body"]


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def openai_request(system, body):
    key = api_key()
    checked(
        re.fullmatch(r"[!-~]{16,512}", key),
        "未配置 OPENAI_API_KEY，未发送请求。Mac 可运行 quant.py surprise configure 在本机配置，勿粘贴到聊天或代码中。",
    )
    payload = {
        "model": MODELS["openai"],
        "store": False,
        "input": body,
        "instructions": system,
        "reasoning": {"effort": "low"},
        "max_output_tokens": MAX_OUTPUT,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "earnings",
                "strict": True,
                "schema": SCHEMA,
            }
        },
    }
    req = request.Request(
        OPENAI,
        json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    try:
        with request.build_opener(NoRedirect).open(req, timeout=100) as resp:
            result = json.loads(resp.read(1024**2))
    except error.HTTPError as exc:
        raise RuntimeError(f"OpenAI HTTP {exc.code}，未自动重试") from None
    except (OSError, ValueError):
        raise RuntimeError("OpenAI 未正常返回，未自动重试") from None
    parts = [
        p
        for item in result.get("output", [])
        if item.get("type") == "message"
        for p in item.get("content", [])
    ]
    checked(
        result.get("status") == "completed"
        and len(parts) == 1
        and parts[0]["type"] == "output_text",
        "OpenAI 返回拒答或不完整，已停止",
    )
    u = result["usage"]
    return {
        "text": parts[0]["text"].strip(),
        "model": result["model"],
        "input_tokens": u["input_tokens"],
        "output_tokens": u["output_tokens"],
    }


def claude_request(system, body):
    """Non-interactive text inference only. No workspace access, MCP servers, skills or tools."""
    cmd = [
        "claude",
        "-p",
        "--model",
        MODELS["claude"],
        "--system-prompt",
        system,
        "--output-format",
        "stream-json",
        "--verbose",
        "--tools",
        "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--setting-sources",
        "user",
        "--settings",
        '{"disableAllHooks":true}',
        "--effort",
        "low",
        "--max-budget-usd",
        "0.10",
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "PATH",
            "HOME",
            "LANG",
            "TMPDIR",
            "USER",
            "LOGNAME",
            "SHELL",
            "TERM",
            "LC_ALL",
        }
    }
    env.update(
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        DISABLE_TELEMETRY="1",
        API_TIMEOUT_MS="45000",
        CLAUDE_CODE_MAX_RETRIES="0",
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run(
                cmd,
                input=body,
                text=True,
                capture_output=True,
                cwd=tmp,
                env=env,
                check=False,
                timeout=80,
            )
    except subprocess.TimeoutExpired as timeout:
        states = []
        for line in (timeout.stdout or b"").splitlines():
            try:
                item = json.loads(line)
                states.append(
                    (item.get("type"), item.get("subtype"), item.get("error_status"))
                )
            except ValueError:
                pass
        safe = re.sub(r"[^a-z0-9_ ,()]", "", str(states[-3:]))[:100]
        raise RuntimeError(
            f"Claude 客户端超时，仅记录事件类型与状态码 {safe}"
        ) from None
    try:
        items = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
        (result,) = [item for item in items if item.get("type") == "result"]
    except ValueError:
        raise RuntimeError(
            f"Claude 客户端未返回结构化回执 (退出码 {p.returncode})"
        ) from None
    checked(
        not any(item.get("tools") for item in items if item.get("subtype") == "init"),
        "云端工具未完全关闭，拒收回执",
    )
    if p.returncode or result.get("is_error") or result.get("subtype") != "success":
        category = "登录、网络或额度"
        msg = str(
            (result.get("result"), result.get("errors"), result.get("subtype"))
        ).lower()
        for match, label in [
            ("not logged", "未登录"),
            ("connect", "网络"),
            ("rate limit", "限流"),
            ("403", "HTTP 403"),
            ("401", "HTTP 401"),
            ("timeout", "超时"),
            ("budget", "预算"),
            ("credit", "余额"),
            ("auth", "认证"),
            ("region", "地区不可用"),
            ("unable", "连接错误"),
            ("timed out", "超时"),
            ("invalid", "请求无效"),
            ("dns", "域名解析"),
            ("access", "访问受限"),
            ("usage limit", "额度限制"),
        ]:
            if match in msg:
                category = label
        http = re.findall(r"\b[45][0-9]{2}\b", msg)
        raise RuntimeError(f"Claude 请求中止（{category} {http[:2]}），不记录错误原文")
    checked(result.get("num_turns") == 1, "仅允许单轮推理")
    usage = result["usage"]
    models = [m for m in result["modelUsage"] if "sonnet" in m]
    checked(len(models) == 1, "模型标识不唯一")
    return {
        "model": models[0],
        "text": result["result"].strip(),
        "input_tokens": sum(
            usage.get(k, 0) or 0
            for k in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
        ),
        "output_tokens": usage["output_tokens"],
        "nominal_usd": round(result["total_cost_usd"], 6),
    }


def key_for(doc, provider):
    return {
        "id": doc["id"],
        "provider": provider,
        "requested": MODELS[provider],
        "source_sha": doc["sha256"],
        "input_sha": fingerprint(prompt(doc)),
        "schema_sha": fingerprint(SCHEMA) if provider == "openai" else None,
    }


def path_for(doc, provider):
    return OUT / "cloud" / provider / (doc["id"] + ".json")


def receipt(doc, provider):
    record = load(path_for(doc, provider))
    checked(
        fingerprint(record["response"]) == record["sha256"]
        and record["request"] == key_for(doc, provider),
        "云端回执与原始输入不一致",
    )
    data = record["response"]
    checked(
        isinstance(data["text"], str)
        and 0 < len(data["text"]) < 12000
        and re.fullmatch(r"[A-Za-z0-9._:-]{1,100}", data["model"])
        and all(
            type(data[k]) is int and data[k] >= 0
            for k in ("input_tokens", "output_tokens")
        )
        and (provider != "openai" or data["model"] == MODELS[provider]),
        "云端回执无效",
    )
    return data


def batch(provider, limit):
    """Check the entire selection, including any existing results, before a paid request."""
    checked(
        provider in MODELS and type(limit) is int and 1 <= limit <= 30,
        "请选择 claude 或 openai，最多 30 份",
    )
    items = list(documents(benchmark_rows()[:limit]))
    checked(len({d["id"] for d in items}) == len(items) == limit, "固定试题缺失或重复")
    for doc in items:
        key_for(doc, provider)
        if path_for(doc, provider).exists():
            receipt(doc, provider)
    return items


def preview(provider, limit=1):
    """Read only local, public documents and cached replies. Never look up credentials or balances."""
    docs = batch(provider, limit)
    pending = [d for d in docs if not path_for(d, provider).exists()]
    return {
        "provider": provider,
        "model": MODELS[provider],
        "documents": len(docs),
        "cached": len(docs) - len(pending),
        "pending": [doc["id"] for doc in pending],
        "output_limit": len(pending) * MAX_OUTPUT if provider == "openai" else None,
    }


def show_plan(provider, limit=1):
    plan = preview(provider, limit)
    n = len(plan["pending"])
    print(f"离线预览　{plan['provider']} / {plan['model']}")
    print(f"固定样本前 {limit} 份，已有有效回执 {plan['cached']} 份，待提交 {n} 份")
    if n:
        print("待提交公告编号　" + "、".join(plan["pending"]))
        if provider == "openai":
            print(
                f"最多 {n} 次 API 请求，合计最多 {plan['output_limit']:,} 个输出 token，输入另计。"
            )
            print(
                "API 与 ChatGPT 分账。请先核实 API 组织的赠送额度和有效期，额度不足可能使用付费余额。"
            )
    print("仅检查本机文件，未读取密钥、查询账户或提交请求。")


def run(provider, limit=1):
    for i, doc in enumerate(batch(provider, limit), 1):
        dest = path_for(doc, provider)
        cached = dest.exists()
        if not cached:
            key = key_for(doc, provider)
            start = time.monotonic()
            call = openai_request if provider == "openai" else claude_request
            response = call(*prompt(doc))
            response.update(seconds=round(time.monotonic() - start, 2), observed=now())
            write_json(
                dest,
                {"request": key, "response": response, "sha256": fingerprint(response)},
            )
        data = receipt(doc, provider)
        print(
            i,
            doc["id"],
            data["model"],
            "缓存" if cached else "新增",
            data["input_tokens"],
            data["output_tokens"],
            "tokens",
            flush=True,
        )


if __name__ == "__main__":
    import sys

    run(sys.argv[1], int(sys.argv[2]))
