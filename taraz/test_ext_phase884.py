#!/usr/bin/env python3
"""Phase 884 tests: memprofile.  A=10x10 double = 800 bytes,
B=1x5 double = 40, c='abcd' char = 8; total 848, largest A."""
from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


env = run_source(
    "A = zeros(10, 10); B = ones(1, 5); c = 'abcd';"
    "[total, info] = memprofile();").env
info = env["info"].data[0][0]
assert float(env["total"][0, 0]) == 848
assert float(info["totalBytes"][0, 0]) == 848
assert float(info["varCount"][0, 0]) == 3
assert info["largestName"] == "A"
assert float(info["largestBytes"][0, 0]) == 800
table = info["table"]
assert table.data[0][0]["Name"] == "A"
assert float(table.data[0][0]["Bytes"][0, 0]) == 800
assert float(table.data[0][0]["Elements"][0, 0]) == 100
assert table.data[0][0]["Class"] == "double"
assert abs(float(table.data[0][0]["SharePercent"][0, 0])
           - 100 * 800 / 848) < 1e-9
# Named subset.
env = run_source(
    "A = zeros(10, 10); B = ones(1, 5);"
    "[total, info] = memprofile({'B'});").env
assert float(env["total"][0, 0]) == 40
assert float(env["info"].data[0][0]["varCount"][0, 0]) == 1
# Logical is 1 byte per element.
env = run_source(
    "L = true(1, 10); [total, info] = memprofile({'L'});").env
assert float(env["total"][0, 0]) == 10
# Cell: 64 overhead per element + contents (1 double each).
env = run_source(
    "C = {1, 2}; [total, info] = memprofile({'C'});").env
assert float(env["total"][0, 0]) == 2 * 64 + 2 * 8
expect_error("[total, info] = memprofile({'nope'});")
expect_error("[total, info] = memprofile('A');")
print("phase 884 memprofile: all tests passed")
