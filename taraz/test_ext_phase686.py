#!/usr/bin/env python3
"""Phase 686 tests: qlearning. Hand-computed corridor values."""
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

# Corridor [0 0 10], gamma 0.9: optimal Q(state2,right)=10,
# Q(state1,right)=0.9*10=9, greedy policy right in both free cells.
src = ("[Q, pol, info] = qlearning([0 0 10], 'Gamma', 0.9, "
       "'Alpha', 0.5, 'Episodes', 4000, 'Seed', 1); ")
assert num(src + "x = pol(1,1);") == 4
assert num(src + "x = pol(1,2);") == 4
assert abs(num(src + "x = Q(2,4);") - 10) < 0.5
assert abs(num(src + "x = Q(1,4);") - 9) < 0.6
assert abs(num(src + "x = info.startValue;") - 9) < 0.6
# Determinism: same seed, identical Q.
q1 = val(src + "x = Q;", "x")
q2 = val(src + "x = Q;", "x")
assert (q1 == q2).all()
# 2-D grid with a pit: goal bottom-right, pit centre.
src2 = ("R = [0 0 0; 0 -10 0; 0 0 10]; "
        "[Q, pol, info] = qlearning(R, 'Gamma', 0.95, 'Alpha', 0.3, "
        "'Episodes', 8000, 'Seed', 2); ")
# From (3,2) right reaches the goal; from (2,3) down reaches it.
assert num(src2 + "x = pol(3,2);") == 4
assert num(src2 + "x = pol(2,3);") == 2
assert num(src2 + "x = info.value(3,2);") > 8
expect_error("qlearning([0 0 10], 'Gamma', 1);")
expect_error("qlearning([0 0 10], 'Alpha', 0);")
expect_error("qlearning([0 0 10], 'Start', [1 3]);")
expect_error("qlearning([0 0 10], 'Bogus', 1);")
print("phase 686 qlearning: all tests passed")
