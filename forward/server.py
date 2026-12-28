"""Local, foreground-only quote reader. No broker, external listener or scheduled job."""

import fcntl
import hmac
import json
import re
import secrets
import socket
import sqlite3
import subprocess
import sys
import threading
import webbrowser
import zlib
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from forward.journal import Journal
from forward.report import BASE_URL, EXPORTS, csv_chunks, overview, page
from forward.util import check, encode
from forward.watch import Engine, clock_info

HOST = "127.0.0.1"
PORT = 8769
ID = "ashare-local-paper-v1"
DATA_ERRORS = (
    OSError,
    sqlite3.Error,
    zlib.error,
    ValueError,
    KeyError,
    TypeError,
    StopIteration,
    ArithmeticError,
)


def open_view(url):
    if sys.platform == "darwin":
        subprocess.Popen(["/usr/bin/open", url], close_fds=True)
    else:
        webbrowser.open(url)


def running():
    client = HTTPConnection(HOST, PORT, timeout=2)
    try:
        client.request("GET", "/api/health")
        res = client.getresponse()
        data = json.loads(res.read(8192))
        return (
            res.status == 200 and data.get("id") == ID and data.get("simulated") is True
        )
    except (OSError, ValueError, HTTPException, AttributeError):
        return False
    finally:
        client.close()


def accepts(handler):
    # Require a single literal loopback Host even when no Origin was supplied.
    host = handler.server.server_name
    if handler.headers.get_all("Host", []) != [host]:
        return False
    if (
        handler.path == "/"
        and handler.command == "GET"
        and handler.headers.get("Sec-Fetch-Mode") == "navigate"
    ):
        return True
    origins = handler.headers.get_all("Origin", [])
    return origins in ([], ["http://" + host]) and handler.headers.get(
        "Sec-Fetch-Site", "same-origin"
    ) in {"same-origin", "none", "same-site"}


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, engine, port=PORT):
        self.engine = engine
        self.token = secrets.token_urlsafe(32)
        super().__init__((HOST, port), Handler)
        self.server_name = f"{HOST}:{self.server_port}"
        self.origin = "http://" + self.server_name
        self.home = page(base=self.origin + "/").encode()

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(8)
        return sock, address

    def handle_error(self, request, client_address):
        if not isinstance(
            sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, socket.timeout)
        ):
            print("本机页面请求中断", sys.exc_info()[0].__name__, flush=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "Paper"
    sys_version = ""
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def headers_out(self, code, mime, length=None, filename=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        if length is not None:
            self.send_header("Content-Length", str(length))
        if filename:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{filename}"'
            )
        self.end_headers()

    def send_body(self, body, code=200, mime="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else encode(body)
        self.headers_out(code, mime, len(data))
        if self.command != "HEAD":
            self.wfile.write(data)

    def deny(self, code=403):
        self.send_body({"error": "请求不受支持"}, code)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if len(self.path) > 512 or not accepts(self):
            return self.deny()
        engine = self.server.engine
        parts = urlsplit(self.path)
        if parts.netloc or parts.scheme:
            return self.deny()
        path = parts.path
        if path == "/":
            return self.send_body(self.server.home, mime="text/html; charset=utf-8")
        if path == "/favicon.ico":
            return self.send_body(b"", 204)
        if path == "/api/health":
            return self.send_body(
                {
                    "id": ID,
                    "simulated": True,
                    **clock_info(engine.clock()),
                    **engine.health(),
                }
            )
        if path == "/api/status":
            try:
                query = parse_qs(parts.query, max_num_fields=2)
                known = query.get("head", [""])[0]
                key = query.get("key", [""])[0]
                result = overview(engine.db, engine=engine, known=known, key=key)
                result["token"] = self.server.token
            except DATA_ERRORS as exc:
                return self.send_body(
                    {"error": "读取账本失败 " + type(exc).__name__}, 503
                )
            return self.send_body(result)
        match = re.fullmatch(r"/export/([a-z]+)\.csv", path)
        if match and match[1] in EXPORTS:
            table = match[1]
            chunks = csv_chunks(engine.db, table)
            try:
                first = next(chunks)
            except DATA_ERRORS:
                return self.deny(409)
            self.headers_out(
                200, "text/csv; charset=utf-8", filename="forward_" + table + ".csv"
            )
            if self.command != "HEAD":
                self.wfile.write(first)
                for chunk in chunks:
                    self.wfile.write(chunk)
            return
        return self.deny(404)

    def do_POST(self):
        if self.path not in ("/api/pause", "/api/resume") or not accepts(self):
            return self.deny()
        token = self.headers.get("X-Paper-Token", "")
        key = self.headers.get("X-Paper-Plan", "")
        if (
            self.headers.get("Origin") != self.server.origin
            or not token.isascii()
            or not hmac.compare_digest(token, self.server.token)
            or not re.fullmatch("[a-f0-9]{64}", key)
            or "Transfer-Encoding" in self.headers
            or self.headers.get_all("Content-Length", ["0"]) != ["0"]
        ):
            return self.deny()
        try:
            self.server.engine.control(self.path.split("/")[-1], key)
        except DATA_ERRORS:
            return self.send_body(
                {"error": "计划已变更或账本不可写，请刷新后重试"}, 409
            )
        return self.send_body({"ok": True})


@contextmanager
def exclusive(db):
    with db.path.with_suffix(".lock").open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("已经有一个模拟盘在运行") from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def serve(show=False):
    if running():
        print("本机模拟盘正在运行", BASE_URL)
        if show:
            open_view(BASE_URL)
        return
    db = Journal()
    engine = Engine(db)
    with exclusive(db), LocalServer(engine) as server:
        check(db.state(), "未准备模拟计划")
        print("正在验证模拟账本…", flush=True)
        engine.start()
        worker = threading.Thread(target=engine.run, name="market-watch", daemon=True)
        worker.start()
        print(
            f"\n模拟盘已在本机运行  {BASE_URL}\n保留此窗口并让电脑保持唤醒。关闭终端或按 Control+C 停止。\n开市只读公开报价，休市待命。没有券商接口，不执行真实交易。\n",
            flush=True,
        )
        try:
            if show:
                open_view(BASE_URL)
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            print("模拟盘停止。已入账记录保留。", flush=True)
        finally:
            engine.stop.set()
            worker.join(timeout=12)
