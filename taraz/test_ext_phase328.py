#!/usr/bin/env python3
"""Phase 328 tests: mvaclosed. Hand-traced MVA recursion."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Single node D=2, N=5: server always busy, X=1/2, R=N/X=10, Q=5.
src = "[X, R, Q] = mvaclosed(2, 5); "
assert abs(float(val(src + "x = X;", "x")[0, 0]) - 0.5) < 1e-12
assert abs(float(val(src + "x = R;", "x")[0, 0]) - 10) < 1e-12
assert abs(float(val(src + "x = Q;", "x")[0, 0]) - 5) < 1e-12
# Two symmetric nodes D=[1 1]: N=1: R=[1 1], X=1/2, Q=[.5 .5].
# N=2: R=[1.5 1.5], X=2/3, Q=[1 1].
src1 = "[X, R, Q] = mvaclosed([1 1], 1); "
assert abs(float(val(src1 + "x = X;", "x")[0, 0]) - 0.5) < 1e-12
src2 = "[X, R, Q, info] = mvaclosed([1 1], 2); "
assert abs(float(val(src2 + "x = X;", "x")[0, 0]) - 2 / 3) < 1e-12
assert list(val(src2 + "x = Q;", "x").ravel()) == [1, 1]
assert list(val(src2 + "x = R;", "x").ravel()) == [1.5, 1.5]
xby = val(src2 + "x = info.XbyN;", "x").ravel()
assert abs(xby[0] - 0.5) < 1e-12 and abs(xby[1] - 2 / 3) < 1e-12
assert abs(float(val(src2 + "x = info.bottleneckX;", "x")[0, 0])
           - 1) < 1e-12
# Delay node: D=[1 1], node2 delay, N=2.
# n=1: R=[1,1], X=.5, Q=[.5,.5]; n=2: R=[1.5,1], X=2/2.5=.8,
# Q=[1.2,.8].
src3 = "[X, R, Q] = mvaclosed([1 1], 2, [0 1]); "
assert abs(float(val(src3 + "x = X;", "x")[0, 0]) - 0.8) < 1e-12
Q3 = val(src3 + "x = Q;", "x").ravel()
assert abs(Q3[0] - 1.2) < 1e-12 and abs(Q3[1] - 0.8) < 1e-12
# Conservation: sum Q = N, X monotone, bounded by bottleneck.
src4 = "[X, R, Q, info] = mvaclosed([0.1 0.05 5], 20, [0 0 1]); "
Q4 = val(src4 + "x = Q;", "x").ravel()
assert abs(Q4.sum() - 20) < 1e-9
xby4 = val(src4 + "x = info.XbyN;", "x").ravel()
assert all(xby4[i] <= xby4[i + 1] + 1e-15 for i in range(19))
assert xby4[-1] < 10  # bottleneck 1/0.1
util = val(src4 + "x = info.utilization;", "x").ravel()
assert util[0] <= 1 + 1e-12 and util[1] <= 1 + 1e-12
expect_error("X = mvaclosed([1 -1], 5);")
expect_error("X = mvaclosed([1 1], 0);")
expect_error("X = mvaclosed([1 1], 5, [0 2]);")
print("phase 328 mvaclosed: all tests passed")
