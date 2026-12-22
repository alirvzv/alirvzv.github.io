#!/usr/bin/env python3
"""Phase 513 tests: phm2. Closed forms and an independent integral."""
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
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


# Exponential, no covariates: median eta*ln2, mean eta, any age.
e = env("[r, s, t] = phm2(1, 1000, 0, 0, 5000);")
assert abs(float(e["r"][0, 0]) - 1000 * math.log(2)) < 1e-6
assert abs(field(e, "rulMean") - 1000) < 1e-4
assert abs(field(e, "hazardNow") - 0.001) < 1e-12

# Risk score 2 (gamma*z=ln2) halves the exponential median.
e = env(f"[r, s] = phm2(1, 1000, {math.log(2)}, 1, 0);")
assert abs(float(e["r"][0, 0]) - 500 * math.log(2)) < 1e-6
assert abs(field(e, "riskScore") - 2.0) < 1e-12

# Weibull beta=2 age 0: median eta*sqrt(ln2), B10 eta*sqrt(-ln0.9).
e = env("[r, s, t] = phm2(2, 1000, 0, 0, 0);")
assert abs(float(e["r"][0, 0]) - 1000 * math.sqrt(math.log(2))) < 1e-6
assert abs(field(e, "rulB10")
           - 1000 * math.sqrt(-math.log(0.9))) < 1e-6
# Older unit, shorter remaining life under wear-out.
e_old = env("[r, s] = phm2(2, 1000, 0, 0, 800);")
assert float(e_old["r"][0, 0]) < float(e["r"][0, 0])

# Drifting covariate: median checked by independent quadrature of
# h(s) = (2/5000)((2000+s)/5000) exp(0.8*(0.5+0.001 s)).
e = env("[r, s] = phm2(2, 5000, 0.8, 0.5, 2000, 0.001);")
haz = lambda s: (2 / 5000) * ((2000 + s) / 5000) \
    * math.exp(0.8 * (0.5 + 0.001 * s))
cum = lambda s: quad(haz, 0, s)[0]
want = brentq(lambda s: cum(s) - math.log(2), 0, 20000)
assert abs(float(e["r"][0, 0]) - want) < 1e-4 * want

# Improving indicator, defective RUL: h=0.001 exp(-0.01 s),
# H(inf)=0.1, survival floor exp(-0.1)>0.5, median/mean Inf.
e = env("[r, s, t] = phm2(1, 1000, 1, 0, 0, -0.01);")
assert math.isinf(float(e["r"][0, 0]))
assert math.isinf(field(e, "rulMean"))
assert abs(field(e, "survivalFloor") - math.exp(-0.1)) < 1e-9
# B10 still finite: H(s)=-ln0.9=0.105>0.1? No: 0.105>0.1, so B10
# is also Inf; the 5% quantile is finite.
assert math.isinf(field(e, "rulB10"))

expect_error("phm2(0, 1000, 0, 0, 0);")
expect_error("phm2(2, 1000, [0.1 0.2], 0.5, 0);")
expect_error("phm2(2, 1000, 0.1, 0.5, -10);")
print("test_ext_phase513: OK")
