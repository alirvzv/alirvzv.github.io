#!/usr/bin/env python3
"""Phase 689 tests: actorcritic. Right dominates, V rises to goal."""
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

src = "[p, V, info] = actorcritic(5, 'Episodes', 2500, 'Seed', 1); "
p = val(src + "x = p;", "x")
assert abs(p.sum(axis=1) - 1).max() < 1e-12
assert (p[:4, 1] > 0.8).all(), p
v = val(src + "x = V;", "x").ravel()
# Optimal V: state4 ~1, state1 ~0.83; monotone toward the goal.
assert v[3] > v[2] > v[0] > 0.3, v
assert v[3] < 1.2
assert num(src + "x = info.meanReturnTail;") > 0.6
expect_error("actorcritic(1);")
expect_error("actorcritic(5, 'CriticRate', -1);")
print("phase 689 actorcritic: all tests passed")
