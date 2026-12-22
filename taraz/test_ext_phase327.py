#!/usr/bin/env python3
"""Phase 327 tests: assemblyline. Hand cases + feasibility audit."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# t=[3 2 4 2], 1->{2,3}->4, C=6. Sum 11, LB=2. Feasible 2:
# station1 {1,2} load5 or {1,3}=7 no; {1,2}|{3,4} loads 5,6.
src = ("[assign, nSt, info] = assemblyline([3 2 4 2], "
       "[0 1 1 0; 0 0 0 1; 0 0 0 1; 0 0 0 0], 6); ")
assert float(val(src + "x = nSt;", "x")[0, 0]) == 2
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
assign = val(src + "x = assign;", "x").ravel()
loads = val(src + "x = info.loads;", "x").ravel()
assert all(l <= 6 for l in loads) and abs(loads.sum() - 11) < 1e-9
# Precedence respected (same or earlier station).
assert assign[0] <= assign[1] and assign[0] <= assign[2]
assert assign[1] <= assign[3] and assign[2] <= assign[3]
# RPW weights: task1: 3+2+4+2=11, task2: 2+2=4, task3: 4+2=6,
# task4: 2.
rpw = val(src + "x = info.rpw;", "x").ravel()
assert list(rpw) == [11, 4, 6, 2]
eff = float(val(src + "x = info.efficiency;", "x")[0, 0])
assert abs(eff - 11 / 12) < 1e-12
# Pure chain 1->2->3, t=[4 4 4], C=8: stations {1,2},{3} = 2 = LB.
src2 = ("[assign, nSt] = assemblyline([4 4 4], "
        "[0 1 0; 0 0 1; 0 0 0], 8); ")
assert float(val(src2 + "x = nSt;", "x")[0, 0]) == 2
assert list(val(src2 + "x = assign;", "x").ravel()) == [1, 1, 2]
# No precedence, t=[5 5 5 5], C=10: 2 stations exactly.
src3 = "[assign, nSt] = assemblyline([5 5 5 5], zeros(4), 10); "
assert float(val(src3 + "x = nSt;", "x")[0, 0]) == 2
# t=[6 6 6], C=10: LB=ceil(18/10)=2 but each station holds one
# task (6+6>10) so 3 stations; optimal flag must be false.
src4 = ("[assign, nSt, info] = assemblyline([6 6 6], zeros(3), "
        "10); ")
assert float(val(src4 + "x = nSt;", "x")[0, 0]) == 3
assert float(val(src4 + "x = info.lowerBound;", "x")[0, 0]) == 2
assert bool(val(src4 + "x = info.optimal;", "x")[0, 0]) is False
expect_error("a = assemblyline([3 12], zeros(2), 10);")
expect_error("a = assemblyline([3 2], [0 1; 1 0], 10);")
expect_error("a = assemblyline([3 2], zeros(3), 10);")
print("phase 327 assemblyline: all tests passed")
