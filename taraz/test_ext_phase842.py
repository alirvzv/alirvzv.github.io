#!/usr/bin/env python3
"""Phase 842 tests: qalyicer.  Classic hand-worked frontier."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["frontier"][0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# A(0,0) B(1000,.1) C(3000,.25) D(2000,.15) E(5000,.2).
# E strictly dominated by C. ICERs A->B=10000, B->D=20000,
# D->C=10000, so D is extendedly dominated. Frontier A B C with
# ICER C vs B = 2000/0.15 = 13333.33.
frontier, info = run("[frontier, info] = qalyicer([0 1000 3000 "
                     "2000 5000], [0 0.1 0.25 0.15 0.2], 20000);")
assert list(frontier) == [1.0, 2.0, 3.0]
assert list(info["dominated"][0]) == [0, 0, 0, 0, 1]
assert list(info["extendedDominated"][0]) == [0, 0, 0, 1, 0]
icers = info["icerFrontier"][0]
assert math.isnan(icers[0])
assert abs(icers[1] - 10000) < 1e-9
assert abs(icers[2] - 2000 / 0.15) < 1e-6
# NMB at wtp=20000: [0, 1000, 2000, 1000, -1000]; best is C.
assert list(info["nmb"][0]) == [0.0, 1000.0, 2000.0, 1000.0,
                                -1000.0]
assert field(info, "bestStrategy") == 3

# At a low threshold the cheap option wins.
frontier, info = run("[frontier, info] = qalyicer([0 1000 3000], "
                     "[0 0.1 0.25], 5000);")
assert field(info, "bestStrategy") == 1
assert list(frontier) == [1.0, 2.0, 3.0]

# A cheaper-and-better strategy dominates everything else.
frontier, info = run("[frontier, info] = qalyicer([100 200 300], "
                     "[1 0.9 0.8]);")
assert list(frontier) == [1.0]
assert list(info["dominated"][0]) == [0, 1, 1]

# Equal cost: only the best QALY survives.
frontier, info = run("[frontier, info] = qalyicer([100 100 200], "
                     "[0.5 0.8 1.0]);")
assert list(frontier) == [2.0, 3.0]
assert list(info["dominated"][0]) == [1, 0, 0]

expect_error("[frontier, info] = qalyicer([0 100], [0]);")
expect_error("[frontier, info] = qalyicer([0], [0]);")
expect_error("[frontier, info] = qalyicer([0 100], [0 1], -5);")
print("phase 842 qalyicer: all tests passed")
