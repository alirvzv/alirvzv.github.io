#!/usr/bin/env python3
"""Phase 772 tests: mcoption (Monte Carlo + variance reduction).

Reference: Black-Scholes closed form 10.450583572185565 for
S=K=100, T=1, r=0.05, sigma=0.2; the estimator must land within a
few of its own reported standard errors, the control-variate error
must beat the plain error, and a fixed seed must reproduce exactly.
"""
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


price, info = run("[price, info] = mcoption(100, 100, 1, 0.05, 0.2,"
                  " 'call', 200000, 42);")
assert abs(price - 10.450583572185565) < 4 * field(info, "stdErr")
assert abs(price - 10.450583572185565) < 0.05, price
assert field(info, "stdErr") < field(info, "plainStdErr")
assert field(info, "antitheticStdErr") < field(info, "plainStdErr")
assert field(info, "varianceReduction") > 2.0
# Beta exceeds the delta: antithetic averaging shrinks the
# control's variance faster than the covariance.
assert field(info, "controlBeta") > 0.0
# Same seed, same number, bit for bit.
again, _ = run("[price, info] = mcoption(100, 100, 1, 0.05, 0.2,"
               " 'call', 200000, 42);")
assert again == price
# Put against its closed form 5.573526022256971.
put, info = run("[price, info] = mcoption(100, 100, 1, 0.05, 0.2,"
                " 'put', 200000, 7);")
assert abs(put - 5.573526022256971) < 4 * field(info, "stdErr")
assert abs(put - 5.573526022256971) < 0.05, put
# Deep in the money: price near S - K*exp(-rT) = 100 - 95.1229.
deep, info = run("[price, info] = mcoption(100, 50, 1, 0.05, 0.2,"
                 " 'call', 100000, 3);")
assert abs(deep - (100 - 50 * 0.951229424500714)) < 0.05, deep
expect_error("[price, info] = mcoption(100, 100, 1, 0.05, 0);")
expect_error("[price, info] = mcoption(100, 100, -1, 0.05, 0.2);")
expect_error("[price, info] = mcoption(100, 100, 1, 0.05, 0.2,"
             " 'call', 50);")
expect_error("[price, info] = mcoption(100, 100, 1, 0.05, 0.2,"
             " 'call', 3000000);")
expect_error("[price, info] = mcoption(100, 100, 1, 0.05, 0.2,"
             " 'call', 1000, -1);")
print("phase 772 mcoption: all tests passed")
