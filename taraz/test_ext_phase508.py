#!/usr/bin/env python3
"""Phase 508 tests: heavytailed. Hand formulas in the docstring."""
import math

import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def field(e, name):
    return float(e["s"].data[0][0][name][0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# alpha=3, xm=1: E[S]=3/2, E[S^2]=3, lambda=0.4 -> rho=0.6,
# Wq = 0.4*3/(2*0.4) = 1.5.  Tail: rho/(1-rho)*(1/3)(1/x)^2 = 0.5/x^2.
e = env("[t, s] = heavytailed(0.4, 3, 1, [10 100]);")
assert abs(field(e, "rho") - 0.6) < 1e-12
assert abs(field(e, "meanService") - 1.5) < 1e-12
assert abs(field(e, "meanWq") - 1.5) < 1e-12
assert abs(field(e, "tailExponent") - 2.0) < 1e-12
assert np.allclose(e["t"][:, 1], [0.5 / 100, 0.5 / 10000], rtol=1e-12)
# 99% quantile solves 0.5/x^2=0.01 -> x=sqrt(50).
assert abs(field(e, "quantile99") - math.sqrt(50)) < 1e-10

# 1<alpha<=2: finite load, infinite mean wait and variance.
e = env("[t, s] = heavytailed(0.2, 1.5, 1, 1000);")
assert math.isinf(field(e, "meanWq"))
assert math.isinf(field(e, "varService"))
# E[S]=3, rho=0.6, tail = 1.5*(1/1.5)*(1/1000)^0.5 = 1/sqrt(1000).
assert abs(e["t"][0, 1] - 1 / math.sqrt(1000)) < 1e-12

# Heavier tail (smaller alpha) at equal rho decays slower: ratio of
# tails at x=1e6 grows without bound; check the ordering and the
# exact power ratio for alpha 2.5 vs 3.5 with matched rho=0.5.
# alpha=2.5: E[S]=5/3, lambda=0.3.  alpha=3.5: E[S]=1.4, lambda=5/14.
e1 = env("[t, s] = heavytailed(0.3, 2.5, 1, 1000000);")
e2 = env("[t, s] = heavytailed(5/14, 3.5, 1, 1000000);")
want1 = 1.0 * (1 / 2.5) * (1e-6) ** 1.5
want2 = 1.0 * (1 / 3.5) * (1e-6) ** 2.5
assert abs(e1["t"][0, 1] - want1) < 1e-18
assert abs(e2["t"][0, 1] - want2) < 1e-24
assert e1["t"][0, 1] > 1000 * e2["t"][0, 1]

expect_error("heavytailed(0.4, 1, 1);")        # alpha=1: infinite mean
expect_error("heavytailed(1, 3, 1);")          # rho=1.5 unstable
expect_error("heavytailed(0.4, 3, -1);")
print("test_ext_phase508: OK")
