#!/usr/bin/env python3
"""Phase 447 tests: factorysim. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# No breakdowns, machines [2 3], 3 jobs: machine1 ends 2,4,6;
# machine2 runs 2-5, 5-8, 8-11.
src = "[done, info] = factorysim(3, [2 3]); "
assert list(val(src + "x = done;", "x").ravel()) == [5, 8, 11]
assert num(src + "x = info.makespan;") == 11
assert abs(num(src + "x = info.utilization(1);") - 6 / 11) < 1e-12
assert abs(num(src + "x = info.utilization(2);") - 9 / 11) < 1e-12
assert num(src + "x = info.breakdowns(1);") == 0
assert num(src + "x = info.meanFlowTime;") == 8          # (5+8+11)/3
assert abs(num(src + "x = info.meanWIP;") - 24 / 11) < 1e-12
# Jobs-by-machines matrix: job1 [1 10], job2 [10 1]:
# m1: 0-1, 1-11; m2: 1-11, 11-12.
src2 = "[done, info] = factorysim(2, [1 10; 10 1]); "
assert list(val(src2 + "x = done;", "x").ravel()) == [11, 12]
# Single machine, 4 jobs of 2: done 2,4,6,8, utilisation 1.
src3 = "[done, info] = factorysim(4, 2); "
assert list(val(src3 + "x = done;", "x").ravel()) == [2, 4, 6, 8]
assert num(src3 + "x = info.utilization(1);") == 1
# Breakdowns: seeded reproducibility, makespan only grows, and the
# busy time is still exactly the total processing (preempt-resume).
s1 = "[done, info] = factorysim(20, [2 3], 5, 2, 7); x = info.makespan;"
s2 = "[done, info] = factorysim(20, [2 3], 5, 2, 7); x = info.makespan;"
assert num(s1) == num(s2)
srcb = "[done, info] = factorysim(20, [2 3], 5, 2, 7); "
assert num(srcb + "x = info.makespan;") > 62   # 3 + 19*3 without failures
assert num(srcb + "x = info.breakdowns(1) + info.breakdowns(2);") > 0
assert abs(num(srcb + "x = info.utilization(2) * info.makespan;")
           - 60) < 1e-9                        # busy = 20 jobs * 3
expect_error("[done, info] = factorysim(0, [2 3]);")
expect_error("[done, info] = factorysim(3, [2 -3]);")
expect_error("[done, info] = factorysim(3, [2 3], -1);")
print("phase 447 factorysim: all tests passed")
