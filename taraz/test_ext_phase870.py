#!/usr/bin/env python3
"""Phase 870 tests: inequality.  Hand-computed indices; the
Theil decomposition is checked against the formula written out
independently here."""
import math

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# [0 0 0 10]: one holder of everything among four.
# Gini = (n-1)/n = 3/4.  Theil T = ln 4.  Hoover = 3/4.
# Atkinson(0.5) = 1 - (sqrt(10)/4)^2 / 2.5 = 3/4.  Theil L = Inf
# (zeros), Atkinson(1) = 1.
gini, info = run("[gini, info] = inequality([0 0 0 10]);", "gini")
assert abs(float(gini[0, 0]) - 0.75) < 1e-12
assert abs(field(info, "theilT") - math.log(4)) < 1e-12
assert math.isinf(field(info, "theilL"))
assert abs(field(info, "hoover") - 0.75) < 1e-12
assert abs(field(info, "atkinson05") - 0.75) < 1e-12
assert field(info, "atkinson1") == 1
assert field(info, "mean") == 2.5
lorenz = [[float(v) for v in r] for r in info["lorenz"]]
assert lorenz[0] == [0, 0.25, 0.5, 0.75, 1]
assert lorenz[1] == [0, 0, 0, 0, 1]
# Perfect equality: every index zero, Lorenz on the diagonal.
gini, info = run("[gini, info] = inequality([5 5 5 5]);", "gini")
assert abs(float(gini[0, 0])) < 1e-12
for name in ("theilT", "theilL", "atkinson05", "atkinson1",
             "hoover", "cv"):
    assert abs(field(info, name)) < 1e-12, name
lorenz = [[float(v) for v in r] for r in info["lorenz"]]
assert lorenz[0] == lorenz[1]
# [1 2 3 4]: mean 2.5.  Gini by mean absolute difference:
# sum|x_i-x_j| = 20 over ordered pairs, G = 20/(2*16*2.5)=0.25.
gini, info = run("[gini, info] = inequality([1 2 3 4]);", "gini")
assert abs(float(gini[0, 0]) - 0.25) < 1e-12
theil_t = sum((x / 2.5) * math.log(x / 2.5)
              for x in (1, 2, 3, 4)) / 4
assert abs(field(info, "theilT") - theil_t) < 1e-12
theil_l = -sum(math.log(x / 2.5) for x in (1, 2, 3, 4)) / 4
assert abs(field(info, "theilL") - theil_l) < 1e-12
assert field(info, "median") == 2.5
# Scale invariance: multiplying by 100 changes nothing.
gini2, info2 = run(
    "[gini, info] = inequality([100 200 300 400]);", "gini")
assert abs(float(gini2[0, 0]) - 0.25) < 1e-12
assert abs(field(info2, "theilT") - theil_t) < 1e-12
# Decomposition: group A = [10 10], group B = [30 50].
# Total 100, mean 25.  Between: shares (0.2, 0.8) income vs
# (0.5, 0.5) population.  Within: only B is unequal.
x = [10, 10, 30, 50]
gini, info = run(
    "[gini, info] = inequality([10 10 30 50], [1 1 2 2]);", "gini")
total_t = sum((v / 25) * math.log(v / 25) for v in x) / 4
between = 0.2 * math.log(0.2 / 0.5) + 0.8 * math.log(0.8 / 0.5)
b_theil = sum((v / 40) * math.log(v / 40) for v in (30, 50)) / 2
within = 0.8 * b_theil
assert abs(field(info, "theilT") - total_t) < 1e-12
assert abs(field(info, "theilBetween") - between) < 1e-12
assert abs(field(info, "theilWithin") - within) < 1e-12
assert abs(between + within - total_t) < 1e-12
assert field(info, "nGroups") == 2
means = [float(v) for v in info["groupMeans"][0]]
assert means == [10, 40]
expect_error("[gini, info] = inequality([0 0 0]);")
expect_error("[gini, info] = inequality([1 -2 3]);")
expect_error("[gini, info] = inequality([1 2 3], [1 2]);")
print("phase 870 inequality: all tests passed")
