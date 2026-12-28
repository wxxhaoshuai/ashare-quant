"""Optional browser test fixture. Temporary loopback listener and synthetic ledger only."""

import json
import sys
import threading
from datetime import timedelta
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

from forward.clock_cn import parse
from forward.drill import fake_batch
from forward.journal import Journal
from forward.server import LocalServer
from forward.util import check
from forward.watch import Engine


def exercise_http(server):
    def call(path, method="GET", headers=None, body=None):
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            conn.request(method, path, headers=headers or {}, body=body)
            res = conn.getresponse()
            return res.status, res.read()
        finally:
            conn.close()

    db = server.engine.db
    before = db.head()
    code, payload = call("/api/status")
    check(code == 200, "无法读取临时账本")
    r = json.loads(payload)
    headers = {
        "Origin": server.origin,
        "X-Paper-Token": r["token"],
        "X-Paper-Plan": r["state"]["key"],
    }
    for path, method, h, b, expect in [
        ("/api/status", "GET", {"Host": "outside.invalid"}, None, 403),
        ("/api/status", "GET", {"Origin": "https://outside.invalid"}, None, 403),
        ("/api/status", "GET", {"Sec-Fetch-Site": "cross-site"}, None, 403),
        ("/api/place", "POST", headers, None, 403),
        ("/api/pause", "POST", {}, None, 403),
        ("/api/pause", "POST", {**headers, "Origin": "null"}, None, 403),
        ("/api/pause", "POST", {**headers, "X-Paper-Token": "bad"}, None, 403),
        ("/api/pause", "POST", {**headers, "X-Paper-Plan": "1" * 64}, None, 409),
        ("/api/pause", "POST", headers, b"time=2020-01-01", 403),
        ("/api/pause", "GET", None, None, 404),
        ("/../forward/policy.json", "GET", None, None, 404),
        ("/data/forward/paper.sqlite3", "GET", None, None, 404),
        ("/export/../../../notes.csv", "GET", None, None, 404),
        ("/api/health", "GET", None, None, 200),
        ("/export/nav.csv", "GET", None, None, 200),
    ]:
        check(call(path, method, h, b)[0] == expect, "本地接口限制不符 " + path)
    check(before == db.head(), "拒绝操作改变账本")


def serve_fixture():
    p = Journal().plan()
    with TemporaryDirectory(prefix="paper-browser-") as folder:
        db = Journal(Path(folder) / "browser.sqlite3", create=True)
        db.append("install", p, when=parse(p["signal"] + "T18:00:00+08:00"))
        t = parse(p["session"] + "T09:30:01+08:00")

        def observe(symbols, cfg, *, clock, preferred):
            return fake_batch(
                db.state(),
                t,
                volume=(1 + db.state()["samples"]) * 800_000,
                source=preferred,
            ), []

        engine = Engine(db, clock=lambda: t, fetcher=observe)
        engine.start()
        for _ in range(4):
            engine.step()
            t += timedelta(seconds=10)
        # Hold the fixture clock constant at a fresh time while the browser inspects.
        with LocalServer(engine, port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                exercise_http(server)
                print(server.origin, flush=True)
                sys.stdin.readline()
            finally:
                server.shutdown()
                thread.join(timeout=3)
                db.verify()


if __name__ == "__main__":
    serve_fixture()
