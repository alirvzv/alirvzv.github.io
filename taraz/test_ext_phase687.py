#!/usr/bin/env python3
"""Phase 687 tests: dqn. Chain world: right is optimal everywhere."""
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

# 5-state chain, gamma 0.95: optimal Q(s,right) rises toward the goal:
# state4 -> 1, state3 -> -0.01+0.95, state1 -> about 0.83.
src = "[Q, pol, info] = dqn(5, 'Episodes', 600, 'Seed', 1); "
pol = val(src + "x = pol;", "x").ravel()
assert list(pol[:4]) == [2, 2, 2, 2], pol
q = val(src + "x = Q;", "x")
assert q[3, 1] > 0.7 and q[3, 1] > q[0, 1]
assert q[0, 1] > q[0, 0]
assert num(src + "x = info.meanReturnTail;") > 0.5
assert num(src + "x = info.gradSteps;") > 1000
expect_error("dqn(1);")
expect_error("dqn(5, 'Gamma', 1);")
expect_error("dqn(5, 'BatchSize', 64, 'BufferSize', 32);")
print("phase 687 dqn: all tests passed")
