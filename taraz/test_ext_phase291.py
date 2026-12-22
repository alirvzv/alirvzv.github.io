#!/usr/bin/env python3
"""Phase 291 tests: adtest and jbtest.

Independent references: scipy.stats.anderson (unadjusted A2) and
scipy.stats.jarque_bera; hand skewness/kurtosis formulas; known
behaviour on seeded normal vs exponential samples.
"""
import math

import numpy as np
from scipy import stats as st

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(x):
    x = np.asarray(x, dtype=float).ravel()
    return "[" + "; ".join(repr(float(v)) for v in x) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(42)
xn = rng.normal(3.0, 2.0, size=200)
src = f"[h, p, stat, cv] = adtest({lit(xn)}); "
a2_scipy = st.anderson(xn, "norm").statistic
assert abs(num(src + "x = stat.statistic;") - a2_scipy) < 1e-8
n = len(xn)
assert abs(num(src + "x = stat.adjusted;")
           - a2_scipy * (1 + 0.75 / n + 2.25 / n**2)) < 1e-8
assert num(src + "x = h;") == 0
assert num(src + "x = p;") > 0.05
assert abs(num(src + "x = cv;") - 0.752) < 1e-9  # Stephens 5%

xe = rng.exponential(size=200)
srce = f"[h, p, stat, cv] = adtest({lit(xe)}); "
assert num(srce + "x = h;") == 1
assert num(srce + "x = p;") < 0.001

# Location/scale invariance: A2 unchanged under x -> 10x + 7.
src2 = f"[h, p, stat] = adtest({lit(10 * xn + 7)}); x = stat.statistic;"
assert abs(num(src2) - a2_scipy) < 1e-8

# Jarque-Bera vs scipy and hand formulas.
srcj = f"[h, p, stat, cv] = jbtest({lit(xn)}); "
jb_scipy, p_scipy = st.jarque_bera(xn)
assert abs(num(srcj + "x = stat.statistic;") - jb_scipy) < 1e-8
assert abs(num(srcj + "x = p;") - p_scipy) < 1e-10
xc = xn - xn.mean()
m2 = np.mean(xc**2)
skew = np.mean(xc**3) / m2**1.5
kurt = np.mean(xc**4) / m2**2
assert abs(num(srcj + "x = stat.skewness;") - skew) < 1e-10
assert abs(num(srcj + "x = stat.kurtosis;") - kurt) < 1e-10
assert abs(num(srcj + "x = cv;") - (-2 * math.log(0.05))) < 1e-12
assert num(srcj + "x = h;") == 0

srcje = f"[h, p, stat, cv] = jbtest({lit(xe)}); "
assert num(srcje + "x = h;") == 1
# Exponential skewness is 2, kurtosis 9 in population.
assert abs(num(srcje + "x = stat.skewness;") - 2.0) < 0.6

# Alpha is honoured: stricter level, larger critical value.
cv01 = num(f"[h, p, stat, cv] = jbtest({lit(xn)}, 'Alpha', 0.01); x = cv;")
assert abs(cv01 - (-2 * math.log(0.01))) < 1e-12

expect_error("[h, p] = adtest([1; 2; 3]);")            # too few
expect_error("[h, p] = jbtest(ones(20, 1));")          # constant
expect_error(f"[h, p] = adtest({lit(xn)}, 'Alpha', 1.5);")
print("phase 291 adtest/jbtest: all tests passed")
