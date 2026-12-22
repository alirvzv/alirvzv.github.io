#!/usr/bin/env python3
"""Phase 698 tests: anomaly2. Planted outlier must top the scores."""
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

# Tight grid cluster plus one far point at (10,10).
src = ("g = (0:0.2:1)'; [A, B] = meshgrid(g, g); "
       "X = [A(:), B(:); 10 10]; "
       "[s, info] = anomaly2(X, 'Seed', 1, 'Contamination', 0.05); ")
s = val(src + "x = s;", "x").ravel()
assert s[-1] == s.max() and s[-1] > 0.6, s[-1]
assert s[:-1].max() < s[-1]
flag = val(src + "x = info.isAnomaly;", "x").ravel()
assert bool(flag[-1]) is True
# LOF: same planted point, score well above the inliers' ~1.
src2 = ("g = (0:0.2:1)'; [A, B] = meshgrid(g, g); "
        "X = [A(:), B(:); 10 10]; "
        "[s, info] = anomaly2(X, 'Method', 'lof', 'Neighbors', 5); ")
s2 = val(src2 + "x = s;", "x").ravel()
assert s2[-1] == s2.max() and s2[-1] > 3, s2[-1]
assert s2[:-1].max() < 2
expect_error("anomaly2([1 2; 3 4]);")
expect_error("anomaly2(ones(10,2), 'Method', 'svm');")
expect_error("anomaly2(ones(10,2), 'Contamination', 0.9);")
print("phase 698 anomaly2: all tests passed")
