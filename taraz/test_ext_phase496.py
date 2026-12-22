#!/usr/bin/env python3
"""Phase 496 tests: hubspoke. Hand-computed p=1 and p=n cases."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Three nodes on a line, symmetric flow.  p = 1: middle node is the
# median.  Cost by hand with hub 2: every unit travels via node 2:
# flows 1-2: 5+5 units * 10 = 100; 2-3: 100; 1-3: 1+1 units * 20 = 40.
src = ("[hubs, cost, info] = hubspoke([0 0; 10 0; 20 0], "
       "[0 5 1; 5 0 5; 1 5 0], 1, 0.5); ")
assert num(src + "x = hubs;") == 2
assert abs(num(src + "x = cost;") - 240) < 1e-9
assert bool(val(src + "x = info.exactHubSearch;", "x")[0, 0]) is True
# p = n: every node its own hub, cost = alpha * sum flow*distance.
# sum flow*d = 2*(5*10 + 1*20 + 5*10) = 240, alpha 0.5 -> 120.
src = ("[hubs, cost, info] = hubspoke([0 0; 10 0; 20 0], "
       "[0 5 1; 5 0 5; 1 5 0], 3, 0.5); ")
assert abs(num(src + "x = cost;") - 120) < 1e-9
alloc = val(src + "x = info.allocation;", "x").ravel()
assert list(alloc) == [1, 2, 3]
# alpha = 0 with p = 2 on four line nodes: inter-hub legs are free,
# hubs at nodes 2 and 3 (or symmetric) beat any single hub.
src = ("[hubs, cost, info] = hubspoke([0 0; 10 0; 20 0; 30 0], "
       "ones(4) - eye(4), 2, 0); ")
hubs = val(src + "x = hubs;", "x").ravel()
assert len(hubs) == 2 and len(set(hubs)) == 2
src1 = ("[hubs, cost, info] = hubspoke([0 0; 10 0; 20 0; 30 0], "
        "ones(4) - eye(4), 1, 0); ")
assert num(src + "x = cost;") < num(src1 + "x = cost;")
expect_error("[hubs] = hubspoke([0 0; 10 0], [0 1; 1 0], 3, 0.5);")
expect_error("[hubs] = hubspoke([0 0; 10 0], [0 1; 1 0], 1, 1.5);")
expect_error("[hubs] = hubspoke([0 0; 10 0], [0 -1; 1 0], 1, 0.5);")
print("phase 496 hubspoke: all tests passed")
