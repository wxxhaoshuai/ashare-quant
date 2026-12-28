"""Offline research subcommand for quant.py."""

from growth.design import load
from regime import REPORTS, RULES
from regime.analysis import ARMS, note, pct
from regime.state import snapshot
from regime.study import read, run


def command(action, date=None):
    if action == "inspect":
        from regime.forward import most_recent_week

        sample = most_recent_week(snapshot(load(RULES)))
        if date is None or date == sample["signal"]:
            print(note(sample))
            return
        item = next((w for w in read()["weeks"] if w["signal"] == date), None)
        if not item:
            raise SystemExit(f"{date} 不在可用周信号和单独快照中，未推测或替换日期")
        print(note(item))
        return
    study = run(replay=action == "replay") if action in ("run", "replay") else read()
    if action != "status":
        from regime.report import publish

        publish(study, verify=action in ("replay", "verify"))
    print("三期 · 沪深 300 周度观察 · 2017–2024 开发历史 · 暂不启用环境控仓")
    for key in load(RULES)["arms"]:
        modes = study["result"][key]["standard"]
        print(ARMS[key], "标准成本 · 原策略 → 环境控仓")
        for metric, fmt in [
            ("八年年化", lambda a: pct(a["full"]["cagr"])),
            ("开收盘最大回撤", lambda a: f"{a['full']['risk']['drawdown']:.2%}"),
            ("两年达标", lambda a: f"{len(a['summary']['hits'])}/73"),
        ]:
            print(" ", metric, fmt(modes["off"]), "→", fmt(modes["on"]))
    print(REPORTS / "regime.html")
