#!/usr/bin/env python3
"""Phase 505 tests: tandemqueue.

Large K2 recovers Jackson: L_i = rho_i/(1-rho_i).  Saturated
capacity for mu1=mu2=1, K2=1 is 2/3 by hand (three equiprobable
saturated states), below min(mu1,mu2)=1.
"""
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


# Jackson limit: lambda=1, mu=(2,4), K2=60: L1=1, L2=1/3.
e = env("[p1, p2, s] = tandemqueue(1, 2, 4, 60);")
assert abs(field(e, "L1") - 1.0) < 1e-8
assert abs(field(e, "L2") - 1 / 3) < 1e-8
assert abs(field(e, "throughput") - 1.0) < 1e-12
assert field(e, "probBlocked") < 1e-10
assert abs(e["p1"].sum() - 1) < 1e-10 and abs(e["p2"].sum() - 1) < 1e-10

# Saturated capacity by hand = 2/3; at lambda=0.5 blocking is real
# and node 2 utilisation equals throughput/mu2 = 0.5.
e = env("[p1, p2, s] = tandemqueue(0.5, 1, 1, 1);")
assert abs(field(e, "capacity") - 2 / 3) < 1e-10
assert field(e, "probBlocked") > 0.05
assert abs(field(e, "util2") - 0.5) < 1e-9
assert abs(field(e, "L") - 0.5 * field(e, "W")) < 1e-9
# Blocking inflates L1 beyond the Jackson value rho/(1-rho)=1.
assert field(e, "L1") > 1.0

# Finite K1: loss positive, throughput = lambda(1-loss) exactly.
e = env("[p1, p2, s] = tandemqueue(2, 1, 1, 1, 2);")
assert 0 < field(e, "lossProb") < 1
assert abs(field(e, "throughput")
           - 2 * (1 - field(e, "lossProb"))) < 1e-10
assert field(e, "throughput") < field(e, "capacity") + 1e-9

expect_error("tandemqueue(0.8, 1, 1, 1);")   # lambda > capacity 2/3
expect_error("tandemqueue(1, 2, 2, 0);")
expect_error("tandemqueue(1, 0, 2, 3);")
print("test_ext_phase505: OK")
