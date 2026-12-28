"""Optional foreground alternative for a rejected benchmark reference.

Uses the original server and a single original paper database. A running server
is never restarted or replaced. No cron, background launch or broker connection.
"""

import argparse
import threading

from alpha import safeguard
from alpha.common import guard
from forward import server
from forward.journal import Journal
from p0.continuity import CheckpointEngine


def check_plan(db):
    safeguard.verify_inputs()
    with db.snapshot() as view:
        with view.reader() as conn:
            initial = conn.execute(
                "SELECT kind,head FROM events WHERE seq=1"
            ).fetchone()
        state = view.state()
        guard(
            initial == ("install", safeguard.INITIAL)
            and state["policy"]["paper_only"] is True
            and state["signal"] == safeguard.SIGNAL
            and state["session"] == safeguard.SESSION
            and state["key"] == safeguard.KEY
            and {k: len(b["orders"]) for k, b in state["books"].items()}
            == safeguard.COUNTS,
            "仅支持首期已锁定的虚拟计划",
        )
        if (
            state["paused"]
            or state["holds"]
            or any(b["breached"] for b in state["books"].values())
        ):
            print("原账户处于暂停或风控状态。启动展示服务不会解除限制。")


def serve(show=False):
    if server.running():
        print("原服务已运行，保留当前实例和行情逻辑。未启用备用版本。", server.BASE_URL)
        if show:
            server.open_view(server.BASE_URL)
        return False
    db = Journal()
    with server.exclusive(db):
        check_plan(db)
        engine = CheckpointEngine(db)
        with server.LocalServer(engine) as http:
            engine.start()
            worker = threading.Thread(
                target=engine.run, name="paper-quotes", daemon=True
            )
            worker.start()
            print("备用行情版本仅在本机前台运行。", server.BASE_URL, flush=True)
            print(
                "只有明确的指数前收异常才尝试在下一轮先查另一公开来源。暂停和风控照常生效。",
                flush=True,
            )
            try:
                if show:
                    server.open_view(server.BASE_URL)
                http.serve_forever(poll_interval=0.5)
            except KeyboardInterrupt:
                print("已停止，原模拟账本保留。", flush=True)
            finally:
                engine.stop.set()
                worker.join(timeout=12)
    return True


if __name__ == "__main__":
    args = argparse.ArgumentParser(
        description="仅在已有服务停机时可启用的首日模拟盘备用入口"
    )
    args.add_argument("--open", action="store_true")
    try:
        serve(args.parse_args().open)
    except server.DATA_ERRORS as exc:
        raise SystemExit(
            "未能启动模拟服务，请核查原服务及首期计划 · " + str(exc)[:180]
        ) from None
