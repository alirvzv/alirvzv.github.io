#!/usr/bin/env python3
"""Phase 693 tests: bayesopt. Known minima, hand-checked."""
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

# (x-2)^2+1 on [0,5]: minimum 1 at x=2.
src = ("[x, f, info] = bayesopt(@(x) (x(1)-2)^2 + 1, 0, 5, "
       "'MaxEval', 30, 'Seed', 1); ")
assert abs(num(src + "x = x(1);") - 2) < 0.1
assert abs(num(src + "x = f;") - 1) < 0.01
assert num(src + "x = info.evaluations;") == 30
curve = val(src + "x = info.bestCurve;", "x").ravel()
assert (curve[1:] <= curve[:-1] + 1e-12).all()
# 2-D quadratic bowl, minimum 0 at (1,-1).
src2 = ("[x, f] = bayesopt(@(x) (x(1)-1)^2 + 4*(x(2)+1)^2, "
        "[-3; -3], [3; 3], 'MaxEval', 45, 'Seed', 1); ")
assert num(src2 + "x = f;") < 0.05
assert abs(num(src2 + "x = x(1);") - 1) < 0.25
assert abs(num(src2 + "x = x(2);") + 1) < 0.25
# UCB acquisition also finds it.
src3 = ("[x, f] = bayesopt(@(x) (x(1)-2)^2, 0, 5, 'MaxEval', 30, "
        "'Acquisition', 'ucb', 'Seed', 1); ")
assert abs(num(src3 + "x = x(1);") - 2) < 0.2
expect_error("bayesopt(@(x) x(1), 5, 0);")
expect_error("bayesopt(@(x) x(1), 0, 5, 'Acquisition', 'ts');")
print("phase 693 bayesopt: all tests passed")
