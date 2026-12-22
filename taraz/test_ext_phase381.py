#!/usr/bin/env python3
"""Phase 381 tests: stiffchem. Exact chain / Robertson reference."""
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

# Chain A->B->C, k=[1 100]: A=exp(-t), B=(exp(-t)-exp(-100t))/99.
src = "[t, y, info] = stiffchem([-1 0; 1 -1; 0 1], [1 100], [0 1]," \
      " [1; 0; 0]); "
y = val(src, "y")[-1]
assert abs(y[0] - math.exp(-1)) < 1e-8
assert abs(y[1] - math.exp(-1) / 99) < 1e-8
assert abs(sum(y) - 1) < 1e-9
# Robertson preset at t=40 (Hairer reference).
src2 = "[t, y] = stiffchem('robertson', [0 40]); "
y2 = val(src2, "y")[-1]
assert abs(y2[0] - 0.715826365728394) < 1e-6
assert abs(y2[1] - 9.18553477366594e-06) < 1e-9
assert abs(sum(y2) - 1) < 1e-9
# Reversible A<->B, k=[2 1]: equilibrium A=1/3, B=2/3.
src3 = "[t, y] = stiffchem([-1 1; 1 -1], [2 1], [0 10], [1; 0]); "
y3 = val(src3, "y")[-1]
assert abs(y3[0] - 1 / 3) < 1e-7
assert abs(y3[1] - 2 / 3) < 1e-7
# Second-order dimerisation 2A->B, k=1: A=1/(1+2t) for A(0)=1.
src4 = "[t, y] = stiffchem([-2; 1], 1, [0 1], [1; 0]); "
y4 = val(src4, "y")[-1]
assert abs(y4[0] - 1 / 3) < 1e-8
assert abs(y4[1] - 1 / 3) < 1e-8
# Van der Pol preset: limit-cycle amplitude about 2.
src5 = "[t, y] = stiffchem('vanderpol', [0 30], 'Mu', 10); "
y5 = val(src5, "y")
assert 1.9 < max(abs(y5[:, 0])) < 2.1
expect_error("[t,y] = stiffchem([-1; 1], -1, [0 1], [1; 0]);")
expect_error("[t,y] = stiffchem([-1 0; 1 -1], [1], [0 1], [1; 0]);")
expect_error("[t,y] = stiffchem('hires', [0 1]);")
print("phase 381 stiffchem: all tests passed")
