#!/usr/bin/env python3
"""Phase 944 tests: boundarygen.  Case counts and boundary
values hand-computed; pairwise coverage rechecked here."""
import itertools

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    X = [[float(v) for v in row] for row in env["X"]]
    return X, env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# BVA in 2-D: 4*2+1 = 9 cases, nominal [5 10] first.
X, info = run("[X, info] = boundarygen([0 0], [10 20]);")
assert len(X) == 9 and field(info, "nCases") == 9
assert X[0] == [5, 10]
assert info["labels"].data[0][0] == "nominal"
for point in ([0, 10], [10, 10], [5, 0], [5, 20]):
    assert point in X, point
eps = [float(v) for v in info["eps"][0]]
assert abs(eps[0] - 1e-5) < 1e-15
assert abs(eps[1] - 2e-5) < 1e-15
assert any(abs(r[0] - 1e-5) < 1e-15 and r[1] == 10 for r in X)
assert any(abs(r[0] - (10 - 1e-5)) < 1e-12 and r[1] == 10
           for r in X)

# Robust adds just-outside points: 6*2+1 = 13 cases.
X, info = run(
    "[X, info] = boundarygen([0 0], [10 20], "
    "'Method', 'robust');")
assert len(X) == 13
assert any(r[0] < 0 and r[1] == 10 for r in X)
assert any(r[0] > 10 and r[1] == 10 for r in X)
assert any(r[1] < 0 and r[0] == 5 for r in X)
assert any(r[1] > 20 and r[0] == 5 for r in X)

# Worst case: full 5^2 product, corners included.
X, info = run(
    "[X, info] = boundarygen([0 0], [10 20], "
    "'Method', 'worst');")
assert len(X) == 25
for point in ([0, 0], [0, 20], [10, 0], [10, 20], [5, 10]):
    assert point in X, point

# Integer variable: eps 1, boundary values 0,1,9,10.
X, info = run(
    "[X, info] = boundarygen([0 0], [10 20], "
    "'Integer', [1 0]);")
assert float(info["eps"][0, 0]) == 1
x1_values = sorted(set(r[0] for r in X))
assert x1_values == [0, 1, 5, 9, 10], x1_values

# Pairwise: 4 variables, 3 levels {0,5,10}; every pair of
# values for every pair of variables appears (rechecked here),
# in far fewer than the 81-row full product.
X, info = run(
    "[X, info] = boundarygen([0 0 0 0], [10 10 10 10], "
    "'Method', 'pairwise', 'Seed', 1);")
assert field(info, "pairCoverage") == 1
assert len(X) <= 15, len(X)
for row in X:
    assert all(v in (0, 5, 10) for v in row)
for i, j in itertools.combinations(range(4), 2):
    seen = {(row[i], row[j]) for row in X}
    assert seen == set(itertools.product((0, 5, 10),
                                         repeat=2)), (i, j)

# LHS: 10 points, each dimension hits every stratum once.
X, info = run(
    "[X, info] = boundarygen([0 0 0], [1 1 1], "
    "'Method', 'lhs', 'N', 10, 'Seed', 2);")
assert len(X) == 10
for j in range(3):
    strata = sorted(int(row[j] * 10) for row in X)
    assert strata == list(range(10)), (j, strata)
# Deterministic under the seed.
X2, _ = run(
    "[X, info] = boundarygen([0 0 0], [1 1 1], "
    "'Method', 'lhs', 'N', 10, 'Seed', 2);")
assert X == X2

expect_error("[X, info] = boundarygen([5], [1]);")
expect_error(
    "[X, info] = boundarygen([0], [1], 'Method', 'wild');")
expect_error(
    "[X, info] = boundarygen(zeros(1, 8), ones(1, 8), "
    "'Method', 'worst');")
print("phase 944 boundarygen: all tests passed")
