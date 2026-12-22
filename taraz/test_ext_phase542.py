#!/usr/bin/env python3
"""Phase 542 tests: vikor. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# X = [10 0; 9 9; 0 10], w = [0.6 0.4], benefit.  f* = [10 10],
# f- = [0 0].  Regrets: A [0 1], B [0.1 0.1], C [1 0].
# S = [0.4, 0.1, 0.6], R = [0.4, 0.06, 0.6].
# Q (v=0.5): A = 0.5*(0.3/0.5) + 0.5*(0.34/0.54) = 0.6148,
# B = 0, C = 1.  Advantage 0.6148 >= 1/2 and B best in S and R:
# compromise set {B}.
src = "[Q, info] = vikor([10 0; 9 9; 0 10], [0.6 0.4], [1 1]); "
Q = val(src + "x = Q;", "x").ravel()
S = val(src + "x = info.S;", "x").ravel()
R = val(src + "x = info.R;", "x").ravel()
assert all(abs(a - b) < 1e-12 for a, b in zip(S, [0.4, 0.1, 0.6]))
assert all(abs(a - b) < 1e-12 for a, b in zip(R, [0.4, 0.06, 0.6]))
assert abs(Q[0] - (0.5 * 0.6 + 0.5 * 0.34 / 0.54)) < 1e-12
assert Q[1] == 0 and abs(Q[2] - 1) < 1e-12
ranking = val(src + "x = info.ranking;", "x").ravel()
assert list(ranking) == [2.0, 1.0, 3.0]
comp = val(src + "x = info.compromiseSet;", "x").ravel()
assert list(comp) == [2.0]
assert bool(val(src + "x = info.advantageOk;", "x")[0, 0]) is True
assert bool(val(src + "x = info.stabilityOk;", "x")[0, 0]) is True
# v = 1: Q is scaled S only: A = 0.3/0.5 = 0.6, B = 0, C = 1.
src = "[Q, info] = vikor([10 0; 9 9; 0 10], [0.6 0.4], [1 1], 1); "
Q = val(src + "x = Q;", "x").ravel()
assert abs(Q[0] - 0.6) < 1e-12 and Q[1] == 0 and abs(Q[2] - 1) < 1e-12
# Cost criterion and failed advantage: two close alternatives.
# X = [10 5; 9 4], w [0.5 0.5], types [1 -1]: regrets A [0 1],
# B [1 0]; S = [0.5, 0.5], R = [0.5, 0.5], Q = [0, 0].
# Advantage 0 < 1/(2-1) = 1 fails; compromise set = both.
src = "[Q, info] = vikor([10 5; 9 4], [0.5 0.5], 'bc'); "
Q = val(src + "x = Q;", "x").ravel()
assert list(Q) == [0.0, 0.0]
assert bool(val(src + "x = info.advantageOk;", "x")[0, 0]) is False
comp = val(src + "x = info.compromiseSet;", "x").ravel()
assert list(comp) == [1.0, 2.0]
# Constant criterion does not divide by zero: regret 0 there.
src = "[Q, info] = vikor([10 7; 5 7], [0.5 0.5], [1 1]); "
Q = val(src + "x = Q;", "x").ravel()
assert list(Q) == [0.0, 1.0]
expect_error("[Q, i] = vikor([10 0; 9 9], [0.6 0.4], [1 1], 1.5);")
expect_error("[Q, i] = vikor([10 0; 9 9], [0.6 0.4], [1 2]);")
print("phase 542 vikor: all tests passed")
