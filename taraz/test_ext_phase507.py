#!/usr/bin/env python3
"""Phase 507 tests: fluidqueue.

On-off source, drain c=1, on-rate h=3 (drifts +2/-1), on->off 3,
off->on 1.  Infinite-buffer theory: eta=3/2-1=1/2,
P(X>x)=(3/4)exp(-x/2), mean=3/2.  A large buffer must approach it;
state probabilities must equal the driving chain's stationary law
(1/4 on, 3/4 off) for any buffer.
"""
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


# Large buffer approaches the infinite-buffer closed form.
e = env("[s, t, d] = fluidqueue([-3 3; 1 -1], [2 -1], 40);")
assert abs(field(e, "meanLevel") - 1.5) < 1e-6
assert abs(field(e, "probEmpty") - 0.25) < 1e-6
assert field(e, "overflowRate") < 1e-8
assert np.allclose(e["t"][:, 1], [0.25, 0.75], atol=1e-9)
# Density at x=2 (grid step 2): f = (3/4)(1/2)exp(-1) for total level.
assert abs(e["d"][1, 1] - 0.375 * math.exp(-1)) < 1e-6
assert abs(e["d"][1, 2] - (1 - 0.75 * math.exp(-1))) < 1e-6

# Small buffer: overflow positive, mean below infinite-buffer mean,
# atoms and density integrate to the state law, CDF ends at
# 1 - P(full).
e = env("[s, t, d] = fluidqueue([-3 3; 1 -1], [2 -1], 2);")
assert field(e, "overflowRate") > 0
assert 0 < field(e, "meanLevel") < 1.5
assert np.allclose(e["t"][:, 1], [0.25, 0.75], atol=1e-9)
assert abs(field(e, "probEmpty") + field(e, "probFull")
           + 0 - (e["t"][:, 2].sum() + e["t"][:, 3].sum())) < 1e-12
assert abs(e["d"][-1, 2] - (1 - field(e, "probFull"))) < 1e-12
# Flow balance: mean drift = -overflow + drain lost at empty:
# E[r] = -overflowRate + 1*P(empty atom in off state) ... check the
# identity overflow - probEmpty = -meanDrift + (something >=0) is
# replaced by the exact atom balance below via table columns:
# off-atom balance: 1*atom0(off) = 1*density0(off) (r=-1).
assert abs(e["t"][1, 2] - e["t"][1, 4]) < 1e-9
# on-atom at B balance: 3*atomB(on) = 2*densityB(on).
assert abs(3 * e["t"][0, 3] - 2 * e["t"][0, 5]) < 1e-9

# Overloaded source (mean drift > 0): most mass near full, overflow
# tends to mean drift as B grows.
e = env("[s, t] = fluidqueue([-0.5 0.5; 1 -1], [2 -1], 30);")
assert field(e, "meanDrift") > 0
assert abs(field(e, "overflowRate") - field(e, "meanDrift")) < 0.01
assert field(e, "probFull") > 0.5

expect_error("fluidqueue([-1 1; 1 -1], [0 -1], 5);")   # zero drift
expect_error("fluidqueue([-1 2; 1 -1], [1 -1], 5);")   # row sum != 0
expect_error("fluidqueue([-1 1; 1 -1], [1 -1], -5);")
print("test_ext_phase507: OK")
