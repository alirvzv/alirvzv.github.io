#!/usr/bin/env python3
"""Phase 771 tests: binomopt (CRR binomial tree).

References: one-step tree priced by hand, the Black-Scholes closed
form (S=K=100, T=1, r=0.05, sigma=0.2 call = 10.450583572185565)
for convergence, and the American put early-exercise premium.
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["price"][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# One step by hand: S=K=100, T=1, r=0, sigma=0.2.
u = math.exp(0.2)
d = 1.0 / u
p = (1.0 - d) / (u - d)
expected = p * (100 * u - 100)
price, info = run("[price, info] = binomopt(100, 100, 1, 0, 0.2,"
                  " 'call', 'european', 1);")
assert abs(price - expected) < 1e-12, price
assert abs(field(info, "u") - u) < 1e-15
assert abs(field(info, "riskNeutralProb") - p) < 1e-15
assert abs(field(info, "delta")
           - (100 * u - 100) / (100 * u - 100 * d)) < 1e-12
# Convergence to Black-Scholes with 2000 steps.
price, info = run("[price, info] = binomopt(100, 100, 1, 0.05,"
                  " 0.2, 'call', 'european', 2000);")
assert abs(price - 10.450583572185565) < 0.01, price
assert field(info, "earlyExercisePremium") == 0.0
# Put-call parity on the same tree (European).
call, _ = run("[price, info] = binomopt(90, 110, 0.5, 0.03, 0.3,"
              " 'call', 'european', 400);")
put, _ = run("[price, info] = binomopt(90, 110, 0.5, 0.03, 0.3,"
             " 'put', 'european', 400);")
assert abs(call - put - (90 - 110 * math.exp(-0.015))) < 0.02
# American put: premium strictly positive, at least intrinsic value.
price, info = run("[price, info] = binomopt(80, 100, 1, 0.05, 0.2,"
                  " 'put', 'american', 500);")
assert price >= 20.0
assert field(info, "earlyExercisePremium") > 0.1
assert price > field(info, "europeanPrice")
# American call without dividends equals European (no early exercise).
price, info = run("[price, info] = binomopt(120, 100, 1, 0.05, 0.25,"
                  " 'call', 'american', 500);")
assert abs(field(info, "earlyExercisePremium")) < 1e-9
# Dividend yield lowers the call.
with_q, _ = run("[price, info] = binomopt(100, 100, 1, 0.05, 0.2,"
                " 'call', 'european', 500, 0.04);")
without_q, _ = run("[price, info] = binomopt(100, 100, 1, 0.05, 0.2,"
                   " 'call', 'european', 500);")
assert with_q < without_q - 1.0
expect_error("[price, info] = binomopt(-100, 100, 1, 0.05, 0.2);")
expect_error("[price, info] = binomopt(100, 100, 0, 0.05, 0.2);")
expect_error("[price, info] = binomopt(100, 100, 1, 0.05, -0.2);")
expect_error("[price, info] = binomopt(100, 100, 1, 0.05, 0.2,"
             " 'straddle');")
expect_error("[price, info] = binomopt(100, 100, 1, 0.05, 0.2,"
             " 'call', 'european', 6000);")
print("phase 771 binomopt: all tests passed")
