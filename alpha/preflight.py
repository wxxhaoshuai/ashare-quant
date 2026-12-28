"""One-shot, read-only power and simulated service check for the opening day."""

import re
import subprocess
import sys
from http.client import HTTPException

from alpha import safeguard


def assess_power(source, settings):
    """Treat contradictory and partial pmset reports as unconfirmed."""
    source = source.lower()
    charge = re.search(r"\b(\d{1,3})%", source)
    label = f" · 电量 {charge[0]}" if charge else ""
    idle = re.search(r"(?m)^\s*sleep\s+(\d+)\b", settings)
    if "'battery power'" in source:
        return False, "电池供电" + label + "。请接通电源，确认电量不再下降。"
    if "'ac power'" not in source or re.search(r"\bdischarging\b", source):
        return False, "外接供电状态待确认" + label + "。请检查充电器和电池状态。"
    if not idle:
        return False, "已接电" + label + "。请确认电脑不会自动睡眠。"
    if int(idle[1]):
        return (
            False,
            "已接电"
            + label
            + f"。空闲睡眠设置为 {idle[1]} 分钟，请确认运行期间电脑保持唤醒。",
        )
    return True, "已接电" + label + "，空闲睡眠设为关闭。"


def _pmset(name):
    return subprocess.run(
        ["/usr/bin/pmset", "-g", name],
        text=True,
        capture_output=True,
        check=True,
        timeout=4,
    ).stdout


def power():
    if sys.platform == "darwin":
        try:
            return assess_power(_pmset("batt"), _pmset("live"))
        except (OSError, UnicodeError, subprocess.SubprocessError):
            pass
    return False, "无法自动核对电源。请确认电脑接电并保持唤醒。"


def main():
    ready, note = power()
    print(("供电检查通过" if ready else "供电需关注") + " · " + note, flush=True)
    try:
        safeguard.show()
    except (SystemExit, OSError, ValueError, HTTPException) as exc:
        print("服务检查未通过 ·", exc)
        print(
            "请先确认本机模拟盘是否运行。若未运行，可双击「启动模拟盘.command」后再检查。"
        )
        return 1
    if not ready:
        print("模拟服务本次检查正常，仍需核实续航和休眠风险。")
    print("请保持开盖、联网，保留启动服务的终端。当前状态不能保证开盘时有合格报价。")
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
