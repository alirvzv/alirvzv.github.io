#!/usr/bin/env python3
"""Phase 688 tests: policygradient. Right must dominate."""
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

src = "[p, th, info] = policygradient(5, 'Episodes', 4000, 'Seed', 1); "
p = val(src + "x = p;", "x")
assert abs(p.sum(axis=1) - 1).max() < 1e-12
assert (p[:4, 1] > 0.8).all(), p
assert num(src + "x = info.meanReturnTail;") > \
    num(src + "x = info.meanReturnHead;")
# Baseline value rises toward the goal.
v = val(src + "x = info.baseline;", "x").ravel()
assert v[3] > v[0] > -0.5
expect_error("policygradient(1);")
expect_error("policygradient(5, 'LearnRate', 0);")
expect_error("policygradient(5, 'Gamma', 1.5);")
print("phase 688 policygradient: all tests passed")
