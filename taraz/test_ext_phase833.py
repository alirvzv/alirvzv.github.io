#!/usr/bin/env python3
"""Phase 833 tests: r0est.

Oracles: pure exponential incidence with a fixed serial lag d
gives Rt = exp(r*d) exactly, and Euler-Lotka must agree; constant
incidence gives Rt = 1; a step down in transmission shows in Rt.
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["Rt"][0], env["info"].data[0][0]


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


# I_t = 100 * 1.1^t, serial interval fixed at lag 3, window 1:
# Rt = 1.1^3 = 1.331 exactly wherever defined.
inc = [100 * 1.1 ** t for t in range(20)]
rt, info = run(f"[Rt, info] = r0est({vec_str(inc)}, [0 0 1], 1);")
assert all(math.isnan(v) for v in rt[:3])
for v in rt[3:]:
    assert abs(v - 1.331) < 1e-9
assert abs(field(info, "latestRt") - 1.331) < 1e-9
assert abs(field(info, "growthRate") - math.log(1.1)) < 1e-9
assert abs(field(info, "rFromGrowth") - 1.331) < 1e-9
assert abs(field(info, "doublingTime")
           - math.log(2) / math.log(1.1)) < 1e-9
assert abs(field(info, "meanSerial") - 3) < 1e-12

# Constant incidence: Rt = 1 for any serial distribution.
rt, info = run("[Rt, info] = r0est(50 * ones(1, 30), "
               "[0.2 0.5 0.3], 7);")
defined = [v for v in rt if not math.isnan(v)]
assert defined and all(abs(v - 1) < 1e-12 for v in defined)
assert abs(field(info, "growthRate")) < 1e-12

# Declining incidence 0.9^t with lag 2: Rt = 0.81 < 1.
inc = [1000 * 0.9 ** t for t in range(25)]
rt, info = run(f"[Rt, info] = r0est({vec_str(inc)}, [0 1], 3);")
assert abs(field(info, "latestRt") - 0.81) < 1e-9
assert math.isinf(field(info, "doublingTime"))

# Unnormalised serial weights are normalised internally.
rt2, _ = run(f"[Rt, info] = r0est({vec_str(inc)}, [0 5], 3);")
assert abs(rt2[-1] - 0.81) < 1e-9

expect_error("[Rt, info] = r0est([1 2 -3 4 5 6 7 8], [0.5 0.5]);")
expect_error("[Rt, info] = r0est([1 2 3], [0.5 0.5], 7);")
expect_error("[Rt, info] = r0est(ones(1, 20), [0 0], 3);")
expect_error("[Rt, info] = r0est(ones(1, 20), [0.5 0.5], 0);")
print("phase 833 r0est: all tests passed")
