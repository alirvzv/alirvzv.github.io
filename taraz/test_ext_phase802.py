#!/usr/bin/env python3
"""Phase 802 tests: dcopf.

Hand case: load 100 MW at bus 2, cheap unit at bus 1
(a=0.05, b=10), expensive at bus 2 (a=0.1, b=20).  Unconstrained
dispatch is all cheap (lambda = 20 gives P1 = 100, P2 = 0); a
60 MW line limit forces P = [60, 40], cost 1740, and the LMPs
are the marginal costs 16 and 28.
"""
from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


gen = "[1 0.05 10 0 0 200; 2 0.1 20 0 0 200]"
# Congested line.
p, info = run(f"[P, info] = dcopf({gen}, [1 2 0.1 60], [0 100]);",
              "P")
assert abs(p[0, 0] - 60) < 1e-6
assert abs(p[1, 0] - 40) < 1e-6
assert abs(field(info, "totalCost") - 1740) < 1e-6
lmp = info["lmp"][0]
assert abs(lmp[0] - 16) < 1e-5
assert abs(lmp[1] - 28) < 1e-5
assert abs(info["lineFlows"][0, 0] - 60) < 1e-6
assert abs(info["lineLoadingPct"][0, 0] - 100) < 1e-6
assert list(info["bindingLines"][0]) == [1]
# Angle: flow 60 MW on x=0.1, base 100 -> theta2 = -0.06 rad.
import math
assert abs(info["anglesDeg"][0, 1] - math.degrees(-0.06)) < 1e-6
# Uncongested: all cheap, uniform price = marginal cost 20.
p, info = run(f"[P, info] = dcopf({gen}, [1 2 0.1 500], [0 100]);",
              "P")
assert abs(p[0, 0] - 100) < 1e-6
assert abs(p[1, 0]) < 1e-6
assert abs(field(info, "totalCost") - 1500) < 1e-6
assert abs(info["lmp"][0, 0] - 20) < 1e-5
assert abs(info["lmp"][0, 1] - 20) < 1e-5
# Three-bus loop: flows obey PTDF physics and limits; balance.
p, info = run(
    "[P, info] = dcopf([1 0.04 8 0 0 300; 3 0.08 16 0 0 300], "
    "[1 2 0.1 90; 2 3 0.1 90; 1 3 0.2 70], [0 60 90]);", "P")
assert abs(p.sum() - 150) < 1e-6
flows = info["lineFlows"][0]
assert all(abs(f) <= lim + 1e-6
           for f, lim in zip(flows, [90, 90, 70]))
# KCL at bus 2: inflow from 1-2 minus outflow 2-3 equals load 60.
assert abs(flows[0] - flows[1] - 60) < 1e-6
expect_error(f"[P, info] = dcopf({gen}, [1 2 0.1 60], [0 500]);")
# A 10 MW line still works: the expensive local unit picks up 90.
p, info = run(f"[P, info] = dcopf({gen}, [1 2 0.1 10], [0 100]);",
              "P")
assert abs(p[0, 0] - 10) < 1e-6
assert abs(p[1, 0] - 90) < 1e-6
expect_error("[P, info] = dcopf([1 0.05 10 0 0 50; "
             "2 0.1 20 0 0 40], [1 2 0.1 60], [0 100]);")
expect_error(f"[P, info] = dcopf({gen}, [1 3 0.1 60], [0 100]);")
print("phase 802 dcopf: all tests passed")
