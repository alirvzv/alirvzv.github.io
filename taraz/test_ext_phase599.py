#!/usr/bin/env python3
"""Phase 599 tests: webapi against a real local HTTP server."""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import mr
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


SEEN = []
FLAKY = {"count": 0}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _handle(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        SEEN.append({"method": self.command, "path": parsed.path,
                     "query": parse_qs(parsed.query),
                     "headers": dict(self.headers),
                     "body": body})
        if parsed.path == "/flaky":
            FLAKY["count"] += 1
            if FLAKY["count"] < 3:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"later")
                return
        if parsed.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/echo")
            self.end_headers()
            return
        if parsed.path == "/missing":
            payload = json.dumps({"error": "not found"}).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if parsed.path == "/text":
            payload = "سلام taraz".encode()
            self.send_response(200)
            self.send_header("Content-Type",
                             "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        payload = json.dumps({
            "method": self.command,
            "values": [1, 2, 3],
            "nested": {"ok": True},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Custom", "yes")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle
    do_PATCH = _handle
    do_DELETE = _handle
    do_HEAD = _handle


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{port}"

try:
    e = env(f"[data, info] = webapi('{base}/echo', 'Query', "
            "struct('page', 2, 'q', 'a b'), 'Headers', "
            "{'X-Test', 'taraz'});")
    assert SEEN[-1]["query"] == {"page": ["2"], "q": ["a b"]}
    assert SEEN[-1]["headers"].get("X-test") == "taraz" or \
        SEEN[-1]["headers"].get("X-Test") == "taraz"
    data = e["data"].data[0][0]
    assert list(data["values"][0]) == [1.0, 2.0, 3.0]
    assert data["nested"].data[0][0]["ok"][0, 0] == 1.0
    info = e["info"].data[0][0]
    assert info["status"][0, 0] == 200
    assert info["headers"].data[0][0]["X_Custom"] == "yes"

    e = env(f"[data, info] = webapi('POST', '{base}/items', "
            "'Body', struct('name', 'taraz', 'count', 3), "
            "'BearerToken', 'secret-token');")
    assert json.loads(SEEN[-1]["body"]) == {"name": "taraz",
                                            "count": 3}
    assert SEEN[-1]["headers"]["Authorization"] == \
        "Bearer secret-token"
    ctype = {k.lower(): v for k, v in
             SEEN[-1]["headers"].items()}["content-type"]
    assert ctype == "application/json"

    for method in ("PUT", "PATCH", "DELETE"):
        env(f"data = webapi('{method}', '{base}/items/7');")
        assert SEEN[-1]["method"] == method

    env(f"data = webapi('GET', '{base}/echo', 'Username', 'u', "
        "'Password', 'p');")
    assert SEEN[-1]["headers"]["Authorization"] == "Basic " + \
        base64.b64encode(b"u:p").decode()

    e = env(f"[data, info] = webapi('{base}/redirect');")
    assert e["info"].data[0][0]["url"].endswith("/echo")
    assert e["info"].data[0][0]["status"][0, 0] == 200

    e = env(f"data = webapi('{base}/text');")
    assert e["data"] == "سلام taraz"

    e = env(f"[data, info] = webapi('{base}/missing', "
            "'ThrowOnError', false);")
    assert e["info"].data[0][0]["status"][0, 0] == 404
    assert e["data"].data[0][0]["error"] == "not found"
    expect_error(f"data = webapi('{base}/missing');")

    e = env(f"[data, info] = webapi('{base}/flaky', "
            "'Retries', 3, 'RetryDelay', 0.01);")
    assert e["info"].data[0][0]["status"][0, 0] == 200
    assert e["info"].data[0][0]["attempts"][0, 0] == 3

    expect_error("data = webapi('ftp://example.com/x');")
    expect_error(f"data = webapi('FETCH', '{base}/echo');")
finally:
    server.shutdown()

example = mr.BUILTIN_HELP["webapi"].split("مثال: ", 1)[1]
e = env(example)
req = e["req"].data[0][0]
assert req["method"] == "POST"
assert req["url"] == "https://api.example.com/items?page=2"
assert json.loads(req["body"]) == {"name": "taraz", "count": 3}
print("phase 599 webapi: all tests passed")
