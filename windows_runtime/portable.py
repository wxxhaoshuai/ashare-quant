"""Entry point for a separate, local Windows paper-trading ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import traceback
import webbrowser
from pathlib import Path

APP = Path(__file__).resolve().parent
DIST = APP.parent
ROOT = DIST.parent
URL = "http://127.0.0.1:8769/"
INFO = DIST / "snapshot.json"
HOME = APP / "reports/index.html"
DB = APP / "data/forward/paper.sqlite3"
REVIEW = APP / "reports/plan_20261229.html"
MENU = """
  1   实时模拟盘        2   总首页         3   周二策略
  4   运行检查          5   复核模拟账本   6   更新牛熊看板
  7   补核收盘          8   更新周计划     9   周二独立复盘
  0   停止本机进程并退出
"""


def require(value, message):
    if not value:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_bundle(full=False):
    require(
        INFO.is_file() and DB.is_file() and HOME.is_file(),
        "请完整解压运行包，缺少文件或账本。不会新建空账户。",
    )
    meta = json.loads(INFO.read_bytes())
    require(meta["paper_only"] is True, "不支持此模式")
    for filename, expected in meta["protected"].items():
        p = DIST / filename
        require(
            p.is_file() and file_hash(p) == expected,
            "文件缺失或被改动，请重新解压到新目录。" + filename,
        )
    if full:
        for filename, expected in meta["runtime"].items():
            p = DIST / filename
            require(
                p.is_file() and file_hash(p) == expected, "运行库不完整。" + filename
            )
    if os.name == "nt":
        require(
            APP.drive and not str(APP).startswith("\\\\"),
            "请将文件解压到电脑本地磁盘，避免两台机器共用网络数据库。",
        )
        require(
            sys.version_info[:2] == (3, 13)
            and sys.maxsize > 2**32
            and Path(sys.executable).resolve() == DIST / "runtime/python.exe",
            "请双击 Start.cmd 使用内置的 64 位运行时。",
        )
        import ctypes

        get_drive_type = ctypes.windll.kernel32.GetDriveTypeW
        get_drive_type.argtypes = [ctypes.c_wchar_p]
        get_drive_type.restype = ctypes.c_uint
        require(
            get_drive_type(str(DB.resolve().anchor)) != 4,
            "模拟账本必须放在本地磁盘，不能使用网络共享盘。",
        )
    return meta


def bootstrap(full=False, *, scoring=False):
    os.chdir(APP)
    meta = check_bundle(full)
    sys.path.insert(0, str(APP))
    os.environ.update(
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="2",
    )
    if os.name == "nt":
        system = Path(os.environ["SystemRoot"])
        os.environ["PATH"] = os.pathsep.join(
            map(
                str,
                [system / "System32", system, DIST / "runtime", DIST / "runtime/DLLs"],
            )
        )
        os.environ.pop("PYTHONHOME", None)
        os.environ.pop("PYTHONPATH", None)
    import winbridge

    winbridge.install(scoring=scoring)
    from alpha.safeguard import verify_inputs
    from forward.clock_cn import iso, now, phase
    from forward.journal import Journal

    require(verify_inputs() == meta["sealed_inputs"], "原始策略文件验证失败")
    require(phase(now()) != "unknown", "超出当前交易日历覆盖范围，请更新日历")
    with Journal().snapshot() as view, view.reader() as connection:
        s = view.state()
        original = connection.execute(
            "select head from events where seq=?", (meta["events"],)
        ).fetchone()
        require(
            original == (meta["head"],)
            and s["policy"]["paper_only"]
            and set(s["books"]) == set(meta["books"]),
            "模拟账本来源不符，请保留目录并检查。",
        )
        require(iso(now()) >= s["asof"], "系统时间早于模拟账本，请同步 Windows 时钟。")
    return meta


def check_disk():
    from forward.util import atomic, sealed

    with tempfile.TemporaryDirectory(dir=DB.parent) as folder:
        p = Path(folder) / "test.json"
        sealed(p, {"test": "模拟"})
        sealed(p, {"test": "模拟"})
        try:
            sealed(p, {"test": "禁止覆盖"})
        except ValueError:
            pass
        else:
            raise ValueError("封存冲突未被拒绝")
        atomic(p, b"OK")
        require(p.read_bytes() == b"OK", "本地磁盘写入失败")


def bring_up(url):
    try:
        if os.name == "nt":
            os.startfile(url if isinstance(url, str) else str(url))
        else:
            webbrowser.open(url if isinstance(url, str) else url.as_uri())
    except OSError:
        print("请在浏览器打开", url)


def exercise_http(db, meta):
    from http.client import HTTPConnection

    from forward.report import EXPORTS
    from forward.server import LocalServer, exclusive
    from forward.util import digest
    from forward.watch import Engine

    with exclusive(db), LocalServer(Engine(db), port=0) as http:
        try:
            with exclusive(db):
                raise AssertionError("重复进程未被拒绝")
        except ValueError:
            pass
        decorate(http)
        worker = threading.Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            for path in [
                "/",
                "/api/health",
                "/api/status",
                *[f"/export/{k}.csv" for k in EXPORTS],
            ]:
                c = HTTPConnection("127.0.0.1", http.server_port, timeout=14)
                try:
                    c.request("GET", path)
                    res = c.getresponse()
                    body = res.read()
                    require(
                        res.status == 200 and len(body) > 0, "本机网页无法访问 " + path
                    )
                finally:
                    c.close()
                if path == "/":
                    require("Windows 独立模拟".encode() in body, "未识别运行版")
                elif path == "/api/status":
                    state = json.loads(body)["state"]
                    require(
                        state["policy"]["paper_only"]
                        and state["key"] == digest(db.plan())
                        and len(state["books"]) == 3,
                        "账户与网页不一致",
                    )
        finally:
            http.shutdown()
            worker.join(timeout=10)
    print("本机页面、3 组账户、8 项导出和重复启动保护已检查。")


def task(action):
    meta = bootstrap(full=action == "test", scoring=action in ("prepare", "test"))
    from types import SimpleNamespace

    from forward import cli
    from forward.clock_cn import LIVE, now, phase
    from forward.journal import Journal

    db = Journal()
    if action == "test":
        check_disk()
        initial = db.head()
        from importlib.metadata import version

        for line in (APP / "requirements.txt").read_text(encoding="utf8").splitlines():
            k, v = line.split("==")
            require(version(k) == v, "运行库版本不匹配 " + k)
        cli.verify(db)
        from market_cycle import report

        data = report.payload(meta["market"])
        require(len(report.summary(data)["indices"]) == 86, "市场指数数据核对失败")
        from forward.util import read
        from tuesday_trial import LOCK, definition

        require(
            initial[0] != meta["events"]
            or definition(db.state(), db.plan()) == read(LOCK)["spec"],
            "次日研究规则不符",
        )
        exercise_http(db, meta)
        require(initial == db.head(), "测试意外写入")
        print("离线测试通过，原始流水及持仓未改变。")
    elif action == "doctor":
        from forward.doctor import doctor

        doctor()
    elif action == "verify":
        with db.snapshot() as view:
            result = view.verify()
            cli.status(view)
            print(
                "核验通过，共",
                result["events"],
                "条记录，成交",
                result["fills"],
                "笔。最大账差",
                result["max_error_fen"],
                "分。",
            )
    elif action == "trial":
        import tuesday_trial

        tuesday_trial.evaluate()
    elif action == "cycle":
        from market_cycle import cli as market

        raise SystemExit(
            market.run(SimpleNamespace(action="fetch", code="000300", json=False))
        )
    elif action in ("prepare", "close"):
        require(
            phase(now()) not in LIVE | {"auction", "closing", "break"},
            "请在非交易时间操作。",
        )
        cli.command(SimpleNamespace(action=action, fetch=True, without_credit=False))
    else:
        raise ValueError("未知操作")


def decorate(http):
    http.home = http.home.replace(
        "<title>模拟盘".encode(), "<title>Windows 独立模拟".encode()
    ).replace("<b>模拟盘</b>".encode(), "<b>Windows 独立模拟</b>".encode())


def menu():
    while True:
        print(MENU)
        choice = input("输入编号并回车，保持此窗口打开  ").strip()
        if choice == "0":
            return
        if choice in ("1", "2", "3"):
            bring_up({"1": URL, "2": HOME, "3": REVIEW}[choice])
            continue
        item = {
            "4": "doctor",
            "5": "verify",
            "6": "cycle",
            "7": "close",
            "8": "prepare",
            "9": "trial",
        }.get(choice)
        if not item:
            continue
        if choice in ("7", "8"):
            print(
                "仅影响 Windows 模拟副本。将使用公开行情"
                + (
                    "补核缺少的收盘记录。"
                    if choice == "7"
                    else "核验并准备下一周的模拟计划。"
                )
            )
            if input("输入 Y 继续，其他键返回  ").strip().upper() != "Y":
                continue
        print("正在处理，请稍候。实时行情仍由本机主进程接收。")
        status = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-X",
                "utf8",
                "-u",
                str(Path(__file__).resolve()),
                "--task",
                item,
            ],
            cwd=APP,
            check=False,
        ).returncode
        if status:
            print("这项操作未完成，请检查上面的提示。本机模拟盘仍在运行。")
        elif item == "cycle":
            bring_up(APP / "reports/market_cycle.html")


def launch():
    print(
        "A 股量化系统  /  Windows 独立模拟盘\n仅使用虚拟资金。本机从快照独立记账，不连接 Mac 或券商。"
    )
    require(os.name == "nt", "日常启动请在 Windows x64 上双击 Start.cmd。")
    meta = bootstrap()
    from forward import cli
    from forward.journal import Journal
    from forward.server import LocalServer, exclusive, running
    from forward.watch import Engine

    if running():
        print("本机 8769 已有模拟服务，未重复启动。请确认已运行的目录。")
        bring_up(URL)
        return
    db = Journal()
    print("起始快照", meta["created"], " · 原始流水", meta["events"], "条")
    print("本机账本", db.path)
    check_disk()

    class BoundServer(LocalServer):
        allow_reuse_address = False

        def server_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

    with exclusive(db):
        engine = Engine(db)
        with BoundServer(engine) as http:
            decorate(http)
            print("正在重放账本并核对成交，请稍候…")
            engine.start()
            cli.status(db)
            market = threading.Thread(
                target=engine.run, name="market-watch", daemon=True
            )
            server = threading.Thread(
                target=http.serve_forever, name="windows-loopback", daemon=True
            )
            server.start()
            market.start()
            try:
                print(
                    "\n本机模拟盘已启动  "
                    + URL
                    + "\n请保持电脑唤醒并联网，关闭浏览器不会停止记账。"
                )
                bring_up(URL)
                menu()
            except (KeyboardInterrupt, EOFError):
                pass
            finally:
                engine.stop.set()
                http.shutdown()
                market.join(timeout=15)
                server.join(timeout=6)
                print("本机模拟已停止。账本保留在本目录。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=["test", "doctor", "verify", "cycle", "prepare", "close", "trial"],
    )
    args = parser.parse_args()
    try:
        if args.task:
            task(args.task)
        else:
            launch()
    except Exception as exc:  # noqa: BLE001 - preserve diagnostics in the double-click console
        print("\n操作未完成", type(exc).__name__, str(exc)[:500])
        print("请完整解压到本地可写的 NTFS 文件夹，保留现有账本。静态首页见", HOME)
        try:
            (ROOT / "diagnostic.txt").write_text(
                traceback.format_exc(limit=12), encoding="utf-8-sig"
            )
            print("错误详情保存在同目录的 diagnostic.txt。")
        except OSError:
            pass
        raise SystemExit(1) from None
