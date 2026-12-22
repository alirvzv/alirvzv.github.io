#!/usr/bin/env python3
"""Phase 400 tests: nsga2 vs analytic ZDT1 Pareto front."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# ZDT1, n=4: f1 = x1, g = 1 + 9*mean(x2..x4),
# f2 = g*(1 - sqrt(f1/g)); true front f2 = 1 - sqrt(f1), f1 in [0,1].
env = run_source(
    "F = @(x) [x(1), (1 + 3*sum(x(2:4))) * "
    "(1 - sqrt(x(1)/(1 + 3*sum(x(2:4)))))]; "
    "[X, Fv, flag, out] = nsga2(F, 4, [0 0 0 0], [1 1 1 1], "
    "'Seed', 3, 'PopSize', 60, 'MaxIter', 80); "
    "fs = out.frontSize;").env
X, Fv = env["X"], env["Fv"]
assert X.shape[1] == 4 and Fv.shape[1] == 2
assert X.shape[0] == Fv.shape[0] == int(env["fs"][0, 0])
assert X.shape[0] >= 15, X.shape
assert np.all(X >= -1e-12) and np.all(X <= 1 + 1e-12)
# Every point close to the analytic front.
gap = Fv[:, 1] - (1 - np.sqrt(np.clip(Fv[:, 0], 0, 1)))
assert np.all(gap > -1e-9) and np.max(gap) < 0.05, gap.max()
# Spread along the front and sorted by f1.
assert Fv[0, 0] < 0.1 and Fv[-1, 0] > 0.9
assert np.all(np.diff(Fv[:, 0]) >= -1e-12)
# Pairwise nondominated (independent check).
for i in range(len(Fv)):
    for j in range(len(Fv)):
        if i != j:
            assert not (np.all(Fv[j] <= Fv[i])
                        and np.any(Fv[j] < Fv[i]))
# Bi-objective quadratic: min [(x-1)^2, (x+1)^2], Pareto x in [-1,1],
# front sqrt(f1) + sqrt(f2) = 2.
env = run_source(
    "[X, Fv] = nsga2(@(x) [(x(1)-1)^2, (x(1)+1)^2], 1, -2, 2, "
    "'Seed', 5, 'PopSize', 40, 'MaxIter', 60);").env
s = np.sqrt(env["Fv"][:, 0]) + np.sqrt(env["Fv"][:, 1])
assert np.max(np.abs(s - 2)) < 0.05, s
assert np.all(np.abs(env["X"]) <= 1.05)
expect_error("[X, F] = nsga2(@(x) sum(x.^2), 2, [-5 -5], [5 5]);")
expect_error("[X, F] = nsga2(@(x) [x(1), x(2)], 2, [-5 -5], "
             "[5 5], 'CrossoverProb', 2);")
print("phase 400 nsga2: all tests passed")
