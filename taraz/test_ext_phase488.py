#!/usr/bin/env python3
"""Phase 488 tests: rqpolicy. Hand-computed / independent expected values."""
import math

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


# Deterministic demand collapses to EOQ: Q = sqrt(2*50*100/1) = 100,
# R = mu*(L+T) = 300, cost = sqrt(2*K*mu*h) = 100.
src = "[R, Q, cost, info] = rqpolicy(100, 0, 2, 1, 50, 1, 10); "
assert abs(num(src + "x = Q;") - 100) < 1e-12
assert abs(num(src + "x = R;") - 300) < 1e-12
assert abs(num(src + "x = cost;") - 100) < 1e-12
# Stochastic optimum satisfies the two first-order conditions,
# checked independently: 1-Phi(z) = h*Q/(p*mu) and
# Q = sqrt(2*mu*(K + p*Eshort)/h), R = mu*(L+T) + z*sigma*sqrt(L+T).
src = "[R, Q, cost, info] = rqpolicy(100, 20, 2, 1, 50, 1, 10); "
z = num(src + "x = info.z;"); q = num(src + "x = Q;")
eshort = num(src + "x = info.expShortageCycle;")
phi_cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
assert abs((1 - phi_cdf) - q / (10 * 100)) < 1e-9
assert abs(q - math.sqrt(2 * 100 * (50 + 10 * eshort))) < 1e-7
assert abs(num(src + "x = R;") - (300 + z * 20 * math.sqrt(3))) < 1e-9
# Loss function check: Eshort = sd*(phi(z) - z*(1-Phi(z))).
sd = 20 * math.sqrt(3)
phi = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
assert abs(eshort - sd * (phi - z * (1 - phi_cdf))) < 1e-9
assert 0 < num(src + "x = info.fillRate;") < 1
# Longer review period raises the reorder point.
r1 = num("[R] = rqpolicy(100, 20, 2, 0, 50, 1, 10); x = R;")
r2 = num("[R] = rqpolicy(100, 20, 2, 2, 50, 1, 10); x = R;")
assert r2 > r1
expect_error("[R] = rqpolicy(0, 20, 2, 1, 50, 1, 10);")
expect_error("[R] = rqpolicy(100, 20, 2, 1, 50, 0, 10);")
expect_error("[R] = rqpolicy(100, -1, 2, 1, 50, 1, 10);")
print("phase 488 rqpolicy: all tests passed")
