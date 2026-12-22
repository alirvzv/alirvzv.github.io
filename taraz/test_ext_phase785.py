#!/usr/bin/env python3
"""Phase 785 tests: barrieropt + asianopt.

Barrier references: Brownian-bridge Monte Carlo values computed
independently during development (400k paths): down-out call
8.681+-0.023, up-out call 0.117+-0.001, down-out put 0.150+-0.001,
up-out put 4.185+-0.013 at S=K=100, T=1, r=0.05, sigma=0.2,
H=90/110; plus exact in/out parity and the degenerate branches
(payoff region beyond the barrier => knock-out worth zero).
Asian: geometric price against its exact formula here, arithmetic
between geometric and vanilla, nSteps=1 collapses to vanilla.
"""
import math

from mr import run_source, EvalError


def run(src, var="price"):
    env = run_source(src).env
    return float(env[var][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


cases = [
    ("call", "downout", 90, 8.681, 0.07),
    ("call", "upout", 110, 0.117, 0.01),
    ("put", "downout", 90, 0.150, 0.01),
    ("put", "upout", 110, 4.185, 0.05),
    ("call", "downin", 90, 1.798, 0.04),
    ("put", "upin", 110, 1.360, 0.03),
]
for kind, typ, barrier, expected, tol in cases:
    price, info = run(
        f"[price, info] = barrieropt(100, 100, 1, 0.05, 0.2,"
        f" {barrier}, '{kind}', '{typ}');")
    assert abs(price - expected) < tol, (kind, typ, price)
    # In/out parity against the vanilla leg.
    assert abs(field(info, "knockInPrice")
               + field(info, "knockOutPrice")
               - field(info, "vanillaPrice")) < 1e-10
# Degenerate: up-out call with barrier below strike is worthless
# (any payoff path crosses the barrier); knock-in = vanilla.
price, info = run("[price, info] = barrieropt(100, 110, 1, 0.05,"
                  " 0.2, 105, 'call', 'upout');")
assert abs(price) < 1e-12
assert abs(field(info, "knockInPrice")
           - field(info, "vanillaPrice")) < 1e-10
price, info = run("[price, info] = barrieropt(100, 90, 1, 0.05,"
                  " 0.2, 95, 'put', 'downout');")
assert abs(price) < 1e-12
# Far barrier: down-out call tends to vanilla.
price, info = run("[price, info] = barrieropt(100, 100, 1, 0.05,"
                  " 0.2, 50, 'call', 'downout');")
assert abs(price - field(info, "vanillaPrice")) < 0.01
# Asian: nSteps=1 is the vanilla option.
price, info = run("[price, info] = asianopt(100, 100, 1, 0.05,"
                  " 0.2, 'call', 1);")
assert abs(price - 10.450583572185565) < 1e-9
# Geometric exact value from its defining moments.
n, T, r, sigma, S, K = 12, 1.0, 0.05, 0.2, 100.0, 100.0
g_mean = math.log(S) + (r - 0.5 * sigma ** 2) * T * (n + 1) / (2 * n)
g_var = sigma ** 2 * T * (n + 1) * (2 * n + 1) / (6 * n * n)
ncdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
d1 = (g_mean - math.log(K) + g_var) / math.sqrt(g_var)
d2 = d1 - math.sqrt(g_var)
geo = math.exp(-r * T) * (math.exp(g_mean + 0.5 * g_var) * ncdf(d1)
                          - K * ncdf(d2))
price, info = run("[price, info] = asianopt(100, 100, 1, 0.05,"
                  " 0.2, 'call', 12);")
assert abs(field(info, "geometricPrice") - geo) < 1e-12
# Arithmetic Asian sits between geometric and vanilla.
assert geo < price < field(info, "vanillaPrice")
# Put Asian: arithmetic average >= geometric average, so the
# arithmetic put is worth less than the geometric put, and both
# sit below the vanilla put.
put_price, info = run("[price, info] = asianopt(100, 100, 1, 0.05,"
                      " 0.2, 'put', 12);")
assert put_price < field(info, "geometricPrice") \
    < field(info, "vanillaPrice")
expect_error("[price, info] = barrieropt(100, 100, 1, 0.05, 0.2,"
             " 110, 'call', 'downout');")
expect_error("[price, info] = barrieropt(100, 100, 1, 0.05, 0.2,"
             " 90, 'call', 'upout');")
expect_error("[price, info] = asianopt(100, 100, 1, 0.05, 0.2,"
             " 'call', 0);")
print("phase 785 barrieropt+asianopt: all tests passed")
