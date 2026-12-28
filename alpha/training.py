"""Isolated training, result archive, and independent statistical cross-check."""

from alpha import OUT, PLAN, design, endpoint, panel, symbolic, symbolic_check
from alpha.common import digest, guard, read, sha, write

DIRECTORY = OUT / "directional"
SEARCH = DIRECTORY / "search.json"
CROSSCHECK = DIRECTORY / "search_check.json"
RECORD = DIRECTORY / "search_receipt.json"


def fit(frame, target, verify=False):
    design.lock()
    endpoint.rationale()
    cfg = read(PLAN)
    X = panel.training(frame, target, cfg)
    leaves = cfg["base"] + cfg["leaves"]
    if verify or RECORD.exists():
        frozen = read(RECORD)
        guard(
            frozen["file"] == sha(SEARCH)
            and frozen["crosscheck"] == sha(CROSSCHECK)
            and frozen["protocol"] == sha(panel.PROTOCOL)
            and frozen["label_review"] == sha(endpoint.REVISION),
            "搜索归档指纹不符",
        )
        result = read(SEARCH)
        guard(
            frozen["digest"] == digest(result)
            and result["features"] == leaves
            and result["config"] == cfg["search"],
            "搜索特征、配置或结果变化",
        )
        guard(
            symbolic._Panel(X, leaves, train=True).input_hash
            == result["train"]["sha256"],
            "当前训练数据与公式归档不一致",
        )
        if verify:
            guard(symbolic.verify(X, result) == frozen["digest"], "重放的搜索结果变化")
            guard(symbolic_check.check(X, result) == read(CROSSCHECK), "独立秩复核不符")
    else:
        result = symbolic.mine(X, leaves, config=cfg["search"])
        other = symbolic_check.check(X, result)
        guard(other["result_digest"] == digest(result), "独立核算搜索输入不符")
        write(SEARCH, result, sealed=True)
        write(CROSSCHECK, other, sealed=True)
        write(
            RECORD,
            {
                "file": sha(SEARCH),
                "digest": digest(result),
                "crosscheck": sha(CROSSCHECK),
                "protocol": sha(panel.PROTOCOL),
                "label_review": sha(endpoint.REVISION),
            },
            sealed=True,
        )
    guard(
        len(result["trials"]) == 672
        and len(result["selected"]) == 6
        and len({r["formula"] for r in result["trials"]}) == 672,
        "公式覆盖数异常",
    )
    return result


def run():
    design.lock()
    x, y, _ = panel.prepare()
    r = fit(x, y, verify=RECORD.exists())
    print(
        f"累计表达式 {len(r['trials'])} · 保留 {len(r['selected'])} · 仅训练期 · {digest(r)}"
    )
    print("独立实现核对", read(CROSSCHECK)["pairs_checked"], "个周秩相关值")
