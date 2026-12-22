#!/usr/bin/env python3
"""Phase 853 tests: plusminus.

Hand case: y generated exactly from intercept 2 and ratings
[5 3 -2 -4] on the design below, so OLS (lambda=0) recovers
them and R^2 = 1.
"""
import numpy as np

from mr import run_source, EvalError


def run(src, var="ratings"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


X = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, 1, 1, -1],
              [-1, 1, -1, 1], [1, -1, -1, 1], [-1, -1, 1, 1]],
             dtype=float)
true = np.array([5.0, 3.0, -2.0, -4.0])
y = 2.0 + X @ true
xsrc = "[" + "; ".join(" ".join(str(int(v)) for v in row)
                       for row in X) + "]"
ysrc = "[" + "; ".join(str(v) for v in y) + "]"
r, info = run(f"[ratings, info] = plusminus({xsrc}, {ysrc}, 0);")
assert np.allclose(r[0], true, atol=1e-8), r
assert abs(info["intercept"][0, 0] - 2.0) < 1e-8
assert abs(info["rSquared"][0, 0] - 1.0) < 1e-9
assert np.allclose(info["residuals"][0], 0, atol=1e-8)
# Ridge shrinks ratings toward zero monotonically in lambda.
norms = []
for lam in (0, 1, 10, 100, 10000):
    r, info = run(f"[ratings, info] = plusminus({xsrc}, {ysrc}, "
                  f"{lam});")
    norms.append(float(np.linalg.norm(r[0])))
assert all(norms[k + 1] < norms[k] for k in range(4)), norms
# Effective df falls with lambda and is below n_players + 1.
_, info_small = run(f"[ratings, info] = plusminus({xsrc}, {ysrc}, 0.01);")
_, info_big = run(f"[ratings, info] = plusminus({xsrc}, {ysrc}, 1000);")
assert info_big["effectiveDf"][0, 0] < info_small["effectiveDf"][0, 0]
assert info_small["effectiveDf"][0, 0] <= 5.0 + 1e-9
# Weights: duplicating a stint with weight 2 equals two copies.
r1, _ = run("[ratings, info] = plusminus([1 -1; 1 -1; -1 1], "
            "[4; 4; -2], 0.5, [2; 1; 1]);")
r2, _ = run("[ratings, info] = plusminus([1 -1; 1 -1; 1 -1; -1 1], "
            "[4; 4; 4; -2], 0.5);")
assert np.allclose(r1, r2, atol=1e-9)
# Collinear pair always together: ridge splits credit evenly,
# raw plus-minus does not separate them at all.
r, info = run("[ratings, info] = plusminus("
              "[1 1 -1; 1 1 -1; -1 -1 1; 1 1 1], [6; 6; -6; 2], 1);")
assert abs(r[0, 0] - r[0, 1]) < 1e-9
assert r[0, 0] > 0 > r[0, 2]
# Help example runs and returns 4 ratings.
r, info = run("[ratings, info] = plusminus([1 1 -1 -1; 1 -1 1 -1; "
              "1 1 1 -1; -1 1 -1 1], [6; 2; 10; -4], 1);")
assert r.shape == (1, 4)
expect_error("[ratings, info] = plusminus([1 -1; 1 -1], [4], 1);")
expect_error("[ratings, info] = plusminus([1 -1], [4], -1);")
expect_error("[ratings, info] = plusminus([1 -1; -1 1], [4; -4], "
             "1, [1; 0]);")
print("phase 853 plusminus: all tests passed")
