"""Run and inspect the local rotation board."""

from growth.design import load
from regime.analysis import ARMS
from rotation import PLAN, REPORTS, intraday, trough
from rotation.monitor import observations
from rotation.report import brief, reports
from rotation.study import read, run


def command(action, when=None):
    if action == "minutes":
        intraday.fetch()
        trough.fetch()
        action = "bounds"
    if action == "bounds":
        intraday.run()
        trough.run()
        action = "report"
    study = run(replay=action == "replay") if action in ("replay", "run") else read()
    if action == "inspect":
        extra = observations(load(PLAN))["series"]
        w = (
            extra[-1]
            if not when
            else next(
                (w for w in study["history"] + extra if w["signal"] == when), None
            )
        )
        if not w:
            raise SystemExit("无该日的完整周记录。请使用实际周收盘日期。")
        print(brief(w))
        print("模拟执行日 " + w["execute"] if w["execute"] else "独立观察，没有下单")
        return
    if action != "status":
        if action in ("verify", "replay"):
            if intraday.DEST.is_file():
                intraday.run(verify=True)
            if trough.DEST.is_file():
                trough.run(verify=True)
        v = reports(study, verify=action in ("verify", "replay"))
        print(brief(v["observations"][-1]))
        print(
            "已复核",
            v["audit"]["accounts"],
            "个模拟账户和",
            v["audit"]["sectors"],
            "个行业周",
        )
    print("四期行业轮动 · 标准成本 · 2017–2024 开发期 · 原策略 → 加入轮动")
    for k in load(PLAN)["arms"]:
        p = study["result"][k]["standard"]
        print(ARMS[k], end="　")
        for mode in ["original", "rotation"]:
            a = p[mode]
            print(
                "年化",
                f"{a['full']['cagr']:.2%}",
                "开收盘回撤",
                f"{a['full']['risk']['drawdown']:.2%}",
                "两年达标",
                f"{len(a['summary']['hits'])}/73",
                end=" → " if mode == "original" else "\n",
            )
    if b := intraday.check(study):
        print(
            "强势股轮动连续账户 · 5 分钟核验上界",
            f"{b['results']['standard']['upper']:.3%}",
            "未启用交易",
        )
    print(REPORTS / "rotation.html")
