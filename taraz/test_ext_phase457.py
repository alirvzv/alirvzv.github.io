#!/usr/bin/env python3
"""Phase 457 tests: warehoussim. Hand-computed pick/pack schedule."""
import math

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 1 picker (3 per line), 1 packer (2 per order), orders of 2 and 1
# lines at time 0. Order 1: pick 0-6, pack 6-8. Order 2: pick 6-9,
# pack 9-11. Cycles 8 and 11; SLA target 10 met by half.
src = ("[tr, info] = warehoussim([0 0], [2 1], 1, 3, 1, 2, 0, 10); "
       "x = [info.pickerUtilization info.packerUtilization "
       "info.meanCycleTime info.slaFraction info.meanPickWait "
       "info.meanPackWait];")
r = run_source(src)
assert list(r.env["tr"][:, 4]) == [8, 11]          # packed times
assert list(r.env["tr"][:, 5]) == [8, 11]          # cycle times
x = r.env["x"].ravel()
assert abs(x[0] - 9 / 11) < 1e-12 and abs(x[1] - 4 / 11) < 1e-12
assert list(x[2:]) == [9.5, 0.5, 3, 0]
# Travel time adds to every pick: 1 order, 2 lines, travel 4,
# 3 per line -> pick 0-10, pack 10-12.
src2 = ("[tr, info] = warehoussim(0, 2, 1, 3, 1, 2, 4); "
        "x = [info.makespan info.slaFraction];")
r2 = run_source(src2)
assert float(r2.env["x"][0, 0]) == 12
assert math.isnan(float(r2.env["x"][0, 1]))        # no SLA target given
# Two pickers work in parallel: both orders picked at once.
src3 = ("[tr, info] = warehoussim([0 0], [2 2], 2, 3, 2, 2); "
        "x = info.makespan;")
r3 = run_source(src3)
assert list(r3.env["tr"][:, 1]) == [0, 0]
assert float(r3.env["x"][0, 0]) == 8               # pick 6 + pack 2
expect_error("[tr, info] = warehoussim([0 0], [2], 1, 3, 1, 2);")
expect_error("[tr, info] = warehoussim([0], [0], 1, 3, 1, 2);")
expect_error("[tr, info] = warehoussim([0], [2], 0, 3, 1, 2);")
print("phase 457 warehoussim: all tests passed")
