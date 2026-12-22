#!/usr/bin/env python3
"""Phase 504 tests: polling, against exact special cases.

One exhaustive queue with deterministic switch s is an M/M/1
multiple-vacation queue: Wq = lambda/(mu(mu-lambda)) + s/2.
One gated queue with zero switch is work-conserving FCFS, hence
exactly M/M/1: Wq = lambda/(mu(mu-lambda)).
Cycle time sum(switch)/(1-rho) is exact.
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


# Exhaustive single queue: lambda=1, mu=2, s=1 -> Wq = 1/2 + 1/2 = 1.
e = env("[t, s] = polling(1, 2, 1, 'exhaustive', 7, 200000);")
wq, half = e["t"][0, 2], e["t"][0, 3]
assert abs(wq - 1.0) < max(4 * half, 0.03), (wq, half)
assert abs(field(e, "cycleTime") - 2.0) < 1e-12
assert abs(field(e, "cycleSim") - 2.0) < 0.05
assert abs(field(e, "utilization") - 0.5) < 1e-12

# Gated single queue, no switch: work-conserving FCFS, Wq = 0.5.
e = env("[t, s] = polling(1, 2, 0, 'gated', 11, 200000);")
wq, half = e["t"][0, 2], e["t"][0, 3]
assert abs(wq - 0.5) < max(4 * half, 0.03), (wq, half)
# With a switch, gated waits longer than exhaustive (arrivals during
# a visit miss the gate), same seed and load.
e_g = env("[t, s] = polling(1, 2, 1, 'gated', 7, 200000);")
e_e = env("[t, s] = polling(1, 2, 1, 'exhaustive', 7, 200000);")
assert e_g["t"][0, 2] > e_e["t"][0, 2] + 0.05

# Symmetric two queues: equal waiting, exact cycle, and limited
# discipline waits longer than exhaustive at the same load/switch.
e_ex = env("[t, s] = polling([1 1], [4 4], 0.5, 'exhaustive', 3, 200000);")
e_li = env("[t, s] = polling([1 1], [4 4], 0.5, 'limited', 3, 200000);")
assert abs(field(e_ex, "cycleTime") - 1.0 / 0.5) < 1e-12
assert abs(e_ex["t"][0, 2] - e_ex["t"][1, 2]) < 0.05
assert e_li["t"][:, 2].mean() > e_ex["t"][:, 2].mean()
# Little: Lq column = lambda * Wq.
assert np.allclose(e_ex["t"][:, 5], e_ex["t"][:, 0] * e_ex["t"][:, 2])

expect_error("polling([3 3], [4 4], 0.5);")        # rho=1.5 unstable
expect_error("polling([1 1], [4 4], 0.5, 'round');")
expect_error("polling([1 1], [4], 0.5);")
print("test_ext_phase504: OK")
