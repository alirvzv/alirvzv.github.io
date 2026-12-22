#!/usr/bin/env python3
"""Phase 537 tests: decisiontree. Hand-computed expected values."""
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

# Payoffs [100 -50; 30 30; 0 80], p = [0.6 0.4]:
# EV = [40, 30, 32], best 1.  EVwPI = 0.6*100 + 0.4*80 = 92,
# EVPI = 92 - 40 = 52.
src = "[best, info] = decisiontree([100 -50; 30 30; 0 80], [0.6 0.4]); "
assert num(src + "x = best;") == 1
ev = val(src + "x = info.expectedValues;", "x").ravel()
assert list(ev) == [40.0, 30.0, 32.0]
assert num(src + "x = info.evWithPerfectInfo;") == 92
assert num(src + "x = info.evpi;") == 52
# Maximin picks alt 2 (worst 30), maximax alt 1 (best 100),
# Laplace means [25, 30, 40] -> alt 3.
assert num(src + "x = info.maximinChoice;") == 2
assert num(src + "x = info.maximaxChoice;") == 1
assert num(src + "x = info.laplaceChoice;") == 3
# Hurwicz alpha 0.5: [25, 30, 40] -> alt 3.
assert num(src + "x = info.hurwiczChoice;") == 3
# Regret vs column maxima [100, 80]: max regret [130, 70, 100],
# minimax regret alt 2.
regret = val(src + "x = info.regret;", "x")
assert list(regret[0]) == [0.0, 130.0]
assert list(regret[1]) == [70.0, 50.0]
assert num(src + "x = info.minimaxRegretChoice;") == 2
# Tree rollback: root decision between chance node (100 w.p. 0.6,
# -50 w.p. 0.4 -> EV 40) and terminal 30.  Root value 40, child 2.
src = ("[value, info] = decisiontree([1 0 0 0; 2 1 0 0; 3 2 0.6 100; "
       "3 2 0.4 -50; 3 1 0 30]); ")
assert abs(num(src + "x = value;") - 40) < 1e-12
vals = val(src + "x = info.nodeValues;", "x").ravel()
assert list(vals) == [40.0, 40.0, 100.0, -50.0, 30.0]
choice = val(src + "x = info.optimalChild;", "x").ravel()
assert choice[0] == 2
# Nested: decision inside chance, node payoff added.
# Root chance: 0.5 -> decision (max of 10, 4) = 10; 0.5 -> terminal
# 20; root payoff -3: value = -3 + 0.5*10 + 0.5*20 = 12.
src = ("[value, info] = decisiontree([2 0 0 -3; 1 1 0.5 0; "
       "3 2 0 10; 3 2 0 4; 3 1 0.5 20]); ")
assert abs(num(src + "x = value;") - 12) < 1e-12
expect_error("[best, info] = decisiontree([100 -50; 30 30], [0.6 0.5]);")
expect_error("[value, info] = decisiontree([2 0 0 0; 3 1 0.5 10; "
             "3 1 0.4 20]);")
expect_error("[value, info] = decisiontree([1 0 0 0; 1 0 0 0]);")
print("phase 537 decisiontree: all tests passed")
