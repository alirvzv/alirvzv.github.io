#!/usr/bin/env python3
"""Phase 690 tests: ppo. Right dominates, KL stays small."""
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

src = "[p, V, info] = ppo(5, 'Iterations', 80, 'Seed', 1); "
p = val(src + "x = p;", "x")
assert abs(p.sum(axis=1) - 1).max() < 1e-12
assert (p[:4, 1] > 0.85).all(), p
v = val(src + "x = V;", "x").ravel()
assert v[3] > v[0] > 0.2, v
assert abs(num(src + "x = info.approxKL;")) < 0.5
assert 0 <= num(src + "x = info.clipFraction;") <= 1
assert num(src + "x = info.meanReturnTail;") > 0.6
expect_error("ppo(1);")
expect_error("ppo(5, 'Clip', 1);")
expect_error("ppo(5, 'Lambda', 2);")
print("phase 690 ppo: all tests passed")
