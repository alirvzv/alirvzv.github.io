#!/usr/bin/env python3
"""Phase 201 tests: seasinv, hand-computed values."""
import math

import numpy as np

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


# Deterministic cycle, service 0.5 => z = 0, lead 1, init 30.
# rop = forecast, order-up-to = f(t)+f(t+1) = 30 every period.
plan = val("[plan, rop, qty] = seasinv([10 20 10 20], 1, 0.5, 30);",
           "plan")
assert plan.shape == (4, 7)
assert np.allclose(plan[:, 1], [10, 20, 10, 20])          # forecast
assert np.allclose(plan[:, 2], [10, 20, 10, 20])          # dynamic rop
assert np.allclose(plan[:, 3], [30, 30, 30, 30])          # order-up-to
assert np.allclose(plan[:, 4], [0, 10, 20, 10])           # order qty
assert np.allclose(plan[:, 5], [20, 0, 0, 0])             # ending stock
assert np.allclose(plan[:, 6], [0, 0, 0, 0])              # shortage
rop = val("[plan, rop, qty] = seasinv([10 20 10 20], 1, 0.5, 30);", "rop")
qty = val("[plan, rop, qty] = seasinv([10 20 10 20], 1, 0.5, 30);", "qty")
assert np.allclose(rop.ravel(), [10, 20, 10, 20])
assert np.allclose(qty.ravel(), [0, 10, 20, 10])

# Two observed cycles: forecast [11 21], sigma sqrt(2) each season.
# service = Phi(1) => z = 1, lead 1 => rop = forecast + sqrt(2).
rop = val("[p, rop] = seasinv([10 20; 12 22], 1, 0.8413447460685429);",
          "rop")
assert np.allclose(rop.ravel(),
                   [11 + math.sqrt(2), 21 + math.sqrt(2)], atol=1e-9)
# Lead 2 wraps the cycle: mean 32, variance 2+2 => rop = 32 + 2 = 34.
rop = val("[p, rop] = seasinv([10 20; 12 22], 2, 0.8413447460685429);",
          "rop")
assert np.allclose(rop.ravel(), [34, 34], atol=1e-9)

# Zero lead, no stock: order arrives at once, no shortage.
plan = val("plan = seasinv([5 5], 0, 0.95, 0);", "plan")
assert np.allclose(plan[:, 6], [0, 0])

for bad in ("seasinv([10 -1], 1);", "seasinv([10 20], 1, 1);",
            "seasinv([10 20], -1);", "seasinv([10 20], 1.5);",
            "seasinv([], 1);"):
    try:
        run_source(bad)
        raise AssertionError(f"expected EvalError: {bad}")
    except EvalError:
        pass

print("test_ext_phase201: all passed")
