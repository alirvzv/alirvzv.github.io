#!/usr/bin/env python3
"""Phase 872 tests: vmap.  x.^2 is genuinely vectorized; x*x on
a square matrix is matrix multiplication and the probe must
reject it, falling back to elementwise squares [1 4; 9 16]
(not A*A = [7 10; 15 22])."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["Y"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


Y, info = run("[Y, info] = vmap(@(x) x.^2, [1 2 3]);")
assert [float(v) for v in Y[0]] == [1, 4, 9]
assert info["method"] == "vectorized"
assert field(info, "vectorized") == 1
assert field(info, "elements") == 3
assert field(info, "probes") == 3
# Same-shape impostor: matrix multiply must be caught.
Y, info = run("[Y, info] = vmap(@(x) x*x, [1 2; 3 4]);")
assert [[float(v) for v in row] for row in Y] == [[1, 4], [9, 16]]
assert info["method"] == "elementwise"
assert field(info, "vectorized") == 0
# Shape-changing whole call: sum collapses, elementwise is identity.
Y, info = run("[Y, info] = vmap(@(x) sum(x), [5 6 7]);")
assert [float(v) for v in Y[0]] == [5, 6, 7]
assert info["method"] == "elementwise"
# Scalar input.
Y, info = run("[Y, info] = vmap(@(x) x+1, 41);")
assert float(Y[0, 0]) == 42
assert field(info, "probes") == 1
expect_error("[Y, info] = vmap(3, [1 2]);")
expect_error("[Y, info] = vmap(@(x) [x x], [1 2]);")
print("phase 872 vmap: all tests passed")
