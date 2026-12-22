#!/usr/bin/env python3
"""Phase 697 tests: imbalanced. Exact counts and SMOTE bounds."""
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

# Majority 20 at origin-ish, minority 4 near (10,10): SMOTE balances
# to 20/20 and synthetic minority points stay in the minority box.
src = ("X = [(1:20)'/20, (1:20)'/20; 10 10; 10.2 10; 10 10.2; "
       "10.2 10.2]; y = [ones(20,1); 2*ones(4,1)]; "
       "[X2, y2, info] = imbalanced(X, y, 'Seed', 1); ")
after = val(src + "x = info.countsAfter;", "x").ravel()
assert list(after) == [20, 20], after
before = val(src + "x = info.countsBefore;", "x").ravel()
assert list(before) == [20, 4]
X2 = val(src + "x = X2;", "x")
y2 = val(src + "x = y2;", "x").ravel()
minor = X2[y2 == 2]
assert minor.min() >= 10 - 1e-12 and minor.max() <= 10.2 + 1e-12
# Determinism.
assert (val(src + "x = X2;", "x") == X2).all()
# Undersample cuts majority to minority size.
src2 = ("X = [(1:20)'/20, (1:20)'/20; 10 10; 10.2 10; 10 10.2; "
        "10.2 10.2]; y = [ones(20,1); 2*ones(4,1)]; "
        "[X2, y2, info] = imbalanced(X, y, 'Method', 'undersample', "
        "'Seed', 1); ")
assert list(val(src2 + "x = info.countsAfter;", "x").ravel()) == [4, 4]
# Weights: n/(2*count) = 24/40 and 24/8.
src3 = ("X = ones(24,2); y = [ones(20,1); 2*ones(4,1)]; "
        "[X2, y2, info] = imbalanced(X, y, 'Method', 'weights'); ")
w = val(src3 + "x = info.weights;", "x").ravel()
assert abs(w[0] - 0.6) < 1e-12 and abs(w[1] - 3.0) < 1e-12
assert val(src3 + "x = X2;", "x").shape == (24, 2)
# Ratio 0.5: minority raised to half the majority.
src4 = ("X = [(1:20)'/20, (1:20)'/20; 10 10; 10.2 10; 10 10.2; "
        "10.2 10.2]; y = [ones(20,1); 2*ones(4,1)]; "
        "[X2, y2, info] = imbalanced(X, y, 'Ratio', 0.5, 'Seed', 1); ")
assert list(val(src4 + "x = info.countsAfter;", "x").ravel()) == [20, 10]
expect_error("imbalanced(ones(10,2), ones(10,1));")
expect_error("imbalanced(ones(10,2), [ones(5,1); 2*ones(5,1)], "
             "'Ratio', 2);")
print("phase 697 imbalanced: all tests passed")
