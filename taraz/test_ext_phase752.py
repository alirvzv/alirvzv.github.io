#!/usr/bin/env python3
"""Phase 752 tests: hyperloglog. Known distinct counts."""
import math

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# 4 distinct among 6 items; linear counting gives ~4.01.
src = "out = hyperloglog({'a','b','c','a','d','b'}, 10); "
est = val(src + "x = out.estimate;")[0, 0]
assert abs(est - 4) < 0.5, est
assert val(src + "x = out.m;")[0, 0] == 1024
assert val(src + "x = out.correction;") == "linear-counting"
assert abs(val(src + "x = out.stdError;")[0, 0]
           - 1.04 / 32) < 1e-12
# 5000 distinct numeric ids, p=12 (m=4096, sigma ~1.6%): within 8%.
src2 = "out = hyperloglog(1:5000, 12); "
est2 = val(src2 + "x = out.estimate;")[0, 0]
assert abs(est2 - 5000) / 5000 < 0.08, est2
# Duplicates never move registers: same estimate with each item x3.
src3 = "out = hyperloglog([1:5000 1:5000 1:5000], 12); "
assert val(src3 + "x = out.estimate;")[0, 0] == est2
assert val(src3 + "x = out.itemCount;")[0, 0] == 15000
# One distinct item repeated: estimate near 1.
src4 = "out = hyperloglog({'only','only','only'}, 8); "
assert abs(val(src4 + "x = out.estimate;")[0, 0] - 1) < 0.1
expect_error("out = hyperloglog({'a'}, 3);")
expect_error("out = hyperloglog({'a'}, 19);")
expect_error("out = hyperloglog({}, 10);")
print("phase 752 hyperloglog: all tests passed")
