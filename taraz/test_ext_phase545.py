#!/usr/bin/env python3
"""Phase 545 tests: bargaining. Hand-computed expected values."""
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

# Symmetric Nash: d = [1 2], pie 10, surplus 7 split evenly:
# x = [1+3.5, 2+3.5] = [4.5, 5.5].
src = "[x, info] = bargaining([1 2], 10); "
x = val(src + "y = x;", "y").ravel()
assert list(x) == [4.5, 5.5]
assert num(src + "y = info.surplus;", "y") == 7
# Weighted [0.75 0.25]: gains [5.25, 1.75], x = [6.25, 3.75].
src = "[x, info] = bargaining([1 2], 10, 'Weights', [0.75 0.25]); "
x = val(src + "y = x;", "y").ravel()
assert list(x) == [6.25, 3.75]
gains = val(src + "y = info.gains;", "y").ravel()
assert list(gains) == [5.25, 1.75]
# Discrete frontier, d = [0 0]: Nash products 16, 25, 16 -> [5 5].
src = "[x, info] = bargaining([0 0], [8 2; 5 5; 2 8]); "
x = val(src + "y = x;", "y").ravel()
assert list(x) == [5.0, 5.0]
assert num(src + "y = info.chosenIndex;", "y") == 2
assert abs(num(src + "y = info.nashProduct;", "y") - 5) < 1e-12
# Kalai-Smorodinsky: ideal [8 8]; ratios min(u/8): [0.25, 0.625,
# 0.25] -> also [5 5].
ks = val(src + "y = info.ksPoint;", "y").ravel()
assert list(ks) == [5.0, 5.0]
ideal = val(src + "y = info.idealPoint;", "y").ravel()
assert list(ideal) == [8.0, 8.0]
# Discrete with disagreement and weights: d=[1 1], U=[9 3; 5 5],
# gains [8 2] vs [4 4]; symmetric Nash sqrt products 4 vs 4 tie ->
# first chosen; weights [0.75 0.25]: 8^.75*2^.25 = 5.66 > 4 -> [9 3].
src = ("[x, info] = bargaining([1 1], [9 3; 5 5], 'Weights', "
       "[0.75 0.25]); ")
x = val(src + "y = x;", "y").ravel()
assert list(x) == [9.0, 3.0]
# Rubinstein: d = [0 0], pie 1, discounts [0.9 0.8]:
# share1 = (1-0.8)/(1-0.72) = 0.2/0.28 = 5/7, share2 = 2/7.
src = ("[x, info] = bargaining([0 0], 1, 'Model', 'rubinstein', "
       "'Discount', [0.9 0.8]); ")
x = val(src + "y = x;", "y").ravel()
assert abs(x[0] - 5 / 7) < 1e-12
assert abs(x[1] - 2 / 7) < 1e-12
# Patient proposer advantage shrinks as discounts -> 1 equally:
# delta = [0.99 0.99]: share1 = 0.01/(1-0.9801) = 0.01/0.0199 ~ 0.5025.
src = ("[x, info] = bargaining([0 0], 1, 'Model', 'rubinstein', "
       "'Discount', [0.99 0.99]); ")
x = val(src + "y = x;", "y").ravel()
assert abs(x[0] - 0.01 / 0.0199) < 1e-12
expect_error("[x, info] = bargaining([6 6], 10);")
expect_error("[x, info] = bargaining([5 5], [4 9; 9 4]);")
expect_error("[x, info] = bargaining([0 0], 1, 'Model', "
             "'rubinstein', 'Discount', [1 0.5]);")
print("phase 545 bargaining: all tests passed")
