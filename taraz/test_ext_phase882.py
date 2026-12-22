#!/usr/bin/env python3
"""Phase 882 tests: automemo.  Second identical call is a hit;
capacity 2 with three distinct inputs evicts the LRU entry, so
repeating the first input misses again."""
from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


env = run_source(
    "automemoClear(); f = @(x) x^2;"
    "y1 = automemo(f, 3); y2 = automemo(f, 3);"
    "y3 = automemo(f, 4); s = automemoInfo();").env
assert float(env["y1"][0, 0]) == 9
assert float(env["y2"][0, 0]) == 9
assert float(env["y3"][0, 0]) == 16
info = env["s"].data[0][0]
assert float(info["hits"][0, 0]) == 1
assert float(info["misses"][0, 0]) == 2
assert float(info["entries"][0, 0]) == 2
assert abs(float(info["hitRate"][0, 0]) - 1 / 3) < 1e-12
# Vector argument cached by value.
env = run_source(
    "automemoClear(); f = @(x) x*2;"
    "a = automemo(f, [1 2]); b = automemo(f, [1 2]);"
    "s = automemoInfo();").env
assert [float(v) for v in env["b"][0]] == [2, 4]
assert float(env["s"].data[0][0]["hits"][0, 0]) == 1
# LRU eviction at capacity 2.
env = run_source(
    "automemoClear(); f = @(x) x+1;"
    "a = automemo(f, 1, 'Capacity', 2);"
    "b = automemo(f, 2); c = automemo(f, 3);"
    "d = automemo(f, 1); s = automemoInfo();").env
info = env["s"].data[0][0]
assert float(info["evictions"][0, 0]) == 2
assert float(info["entries"][0, 0]) == 2
assert float(info["misses"][0, 0]) == 4
assert float(info["hits"][0, 0]) == 0
# Clear reports and resets.
env = run_source("n = automemoClear(); s = automemoInfo();").env
assert float(env["n"][0, 0]) == 2
assert float(env["s"].data[0][0]["entries"][0, 0]) == 0
expect_error("y = automemo(3, 4);")
expect_error("y = automemo(@(x) x, 4, 'Capacity', 0);")
print("phase 882 automemo: all tests passed")
