#!/usr/bin/env python3
"""Phase 172 tests: webfetch / webpost (offline: data: + local server)."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# data: JSON -> struct, hand values a=1, b=[2 3]
src = ("d = webfetch('data:application/json,"
       "%7B%22a%22%3A1%2C%22b%22%3A%5B2%2C3%5D%7D');")
assert val(src + "x = d.a;", "x")[0, 0] == 1
assert list(val(src + "x = d.b;", "x")[0]) == [2.0, 3.0]
assert val("t = webfetch('data:text/plain,hello');", "t") == "hello"
# dry-run webpost: JSON body {"a": 1.0} is 10 bytes
r = val("r = webpost('data:text/plain,ok', struct('a', 1));"
        "n = r.Bytes;", "n")
assert r[0, 0] == 10, r
# real round trip against a local server
seen = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = b'{"v": 42}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        seen["body"] = self.rfile.read(
            int(self.headers["Content-Length"]))
        seen["ctype"] = self.headers["Content-Type"]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true}')


srv = HTTPServer(("127.0.0.1", 0), Handler)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
try:
    got = val(f"d = webfetch('http://127.0.0.1:{port}/x',"
              f" 'Timeout', 5); v = d.v;", "v")
    assert got[0, 0] == 42, got
    ok = val(f"r = webpost('http://127.0.0.1:{port}/y',"
             f" struct('a', 1)); v = r.ok;", "v")
    assert bool(ok[0, 0]) is True, ok
    assert seen["body"] == b'{"a": 1.0}', seen
    assert "application/json" in seen["ctype"], seen
finally:
    srv.shutdown()
# errors: bad scheme, unreachable host (closed local port), bad option
expect_error("d = webfetch('ftp://example.com/x');")
expect_error("d = webfetch('http://127.0.0.1:1/x', 'Timeout', 2);")
expect_error("d = webfetch('data:text/plain,hi', 'Bogus', 1);")
print("phase172 ok")
