"""Offline by default. Download and GPU actions are explicit."""

import subprocess

from disclosures import REPORTS, batch, live
from disclosures.report import reports, summary
from growth.design import load


def command(action, url=None, deploy=False):
    if action == "status":
        data = load(REPORTS / "notices.json")
    else:
        try:
            if action == "fetch":
                for rows, _ in batch.groups().values():
                    batch.fetch(rows)
                return
            if action == "infer":
                for rows, path in batch.groups().values():
                    batch.save_batch(rows, path, deploy=deploy)
                live.run(deploy=deploy)
            if action == "add":
                batch.add(url, deploy=deploy)
                live.run(deploy=deploy)
            if action == "select":
                live.run(deploy=deploy)
        except ValueError as exc:
            raise SystemExit(f"公告未处理，请检查来源或原文。{exc}") from exc
        except FileNotFoundError as exc:
            raise SystemExit(f"缺少本地文件 {exc.filename}。先用 notices fetch 获取固定样例。") from exc
        except subprocess.SubprocessError as exc:
            raise SystemExit(
                "公开 PDF 下载或本地 GPU 推理失败，已中止。缓存可复用，不会发布半份报告。"
            ) from exc
        data = reports(verify=action == "verify")
    print(
        "公告阅读 ·",
        data["model"],
        "·",
        data["device"],
        "· 峰值预留",
        data["peak"],
        "MiB",
    )
    print(summary(data))
    print("　".join(f"{data['status'][k]} {v} 份" for k, v in data["counts"].items()))
    print("所有读数仅供人工复核，不进入回测或交易。")
    print(REPORTS / "notices.html")
