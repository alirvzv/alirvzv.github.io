#!/usr/bin/env python3
"""Phase 835 tests: doseresponse.

Oracle: synthetic curves with known parameters must be recovered;
EC10/EC90 checked against the closed form EC50*(p/(1-p))^(1/hill).
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["params"][0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def vec_str(vals):
    return "[" + " ".join(f"{v:.10g}" for v in vals) + "]"


# Activation: bottom=5, top=105, EC50=10, hill=1.5.
doses = [0.1, 0.3, 1, 3, 10, 30, 100, 300]
resp = [5 + 100 / (1 + (10 / x) ** 1.5) for x in doses]
params, info = run(f"[params, info] = doseresponse("
                   f"{vec_str(doses)}, {vec_str(resp)});")
bottom, top, ec50, hill = params
assert abs(bottom - 5) < 0.05
assert abs(top - 105) < 0.05
assert abs(ec50 - 10) < 0.05
assert abs(hill - 1.5) < 0.01
assert field(info, "rSquared") > 0.999999
assert abs(field(info, "ec10")
           - 10 * (0.1 / 0.9) ** (1 / 1.5)) < 0.05
assert abs(field(info, "ec90")
           - 10 * 9 ** (1 / 1.5)) < 0.2
assert abs(field(info, "span") - 100) < 0.1

# Inhibition: y = 100/(1+(x/10)^2); canonical form has
# bottom=100 (low-dose asymptote), top=0, EC50=10, hill=+2.
resp = [100 / (1 + (x / 10) ** 2) for x in doses]
params, info = run(f"[params, info] = doseresponse("
                   f"{vec_str(doses)}, {vec_str(resp)});")
bottom, top, ec50, hill = params
assert abs(bottom - 100) < 0.05
assert abs(top) < 0.05
assert abs(ec50 - 10) < 0.05
assert abs(hill - 2) < 0.01
# ECp is the dose reaching fraction p of the span from bottom,
# so EC10 < EC50 < EC90 in both directions.
assert field(info, "ec10") < field(info, "ec50") \
    < field(info, "ec90")

# Zero dose included: response there is the bottom asymptote.
doses0 = [0] + doses
resp0 = [5] + [5 + 100 / (1 + (10 / x) ** 1.5) for x in doses]
params, info = run(f"[params, info] = doseresponse("
                   f"{vec_str(doses0)}, {vec_str(resp0)});")
assert abs(params[2] - 10) < 0.05

expect_error("[params, info] = doseresponse([1 2 3], [1 2 3]);")
expect_error("[params, info] = doseresponse([1 2 3 4 5], "
             "[7 7 7 7 7]);")
expect_error("[params, info] = doseresponse([-1 2 3 4 5 6], "
             "[1 2 3 4 5 6]);")
expect_error("[params, info] = doseresponse([1 2 3 4 5], "
             "[1 2 3]);")
print("phase 835 doseresponse: all tests passed")
