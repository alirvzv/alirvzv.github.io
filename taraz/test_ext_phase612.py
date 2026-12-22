#!/usr/bin/env python3
"""Phase 612 tests: sankey. Hand-computed expected values."""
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

# 1 -10-> 2 -10-> 4 and 1 -5-> 3 -5-> 4: total 30, node 4 inflow 15,
# node 1 outflow 15, layers 0/1/1/2, middle nodes perfectly balanced.
src = "[links, info] = sankey([1 1 2 3], [2 3 4 4], [10 5 10 5]); "
assert num(src + "x = info.totalFlow;") == 30
assert num(src + "x = info.layers;") == 3
assert num(src + "x = info.nodes(4, 7);") == 15   # inflow of node 4
assert num(src + "x = info.nodes(1, 8);") == 15   # outflow of node 1
assert num(src + "x = info.nodes(4, 2);") == 2    # layer of node 4
assert num(src + "x = info.maxImbalance;") == 0
# Node 1 alone in layer 0 spans the full height; its 10-wide link
# has width 10/15 of the unit height.
assert num(src + "x = info.nodes(1, 5);") == 0
assert num(src + "x = info.nodes(1, 6);") == 1
assert abs(num(src + "x = links(1, 4);") - 10 / 15) < 1e-12
# Crossing pair 1->4, 2->3 starts crossed; barycentre sweep uncrosses.
src = "[links, info] = sankey([1 2], [4 3], [1 1]); "
assert num(src + "x = info.crossingsBefore;") == 1
assert num(src + "x = info.crossingsAfter;") == 0
# Duplicate links merge into one.
src = "[links, info] = sankey([1 1], [2 2], [1 2]); "
assert num(src + "x = size(links, 1);") == 1
assert num(src + "x = links(1, 3);") == 3
# Imbalance is exposed: node 2 receives 10, sends 4.
src = "[links, info] = sankey([1 2], [2 3], [10 4]); "
assert num(src + "x = info.nodes(2, 9);") == 6
assert num(src + "x = info.maxImbalance;") == 6
expect_error("[l, i] = sankey([1 2], [2 1], [1 1]);")   # cycle
expect_error("[l, i] = sankey([1], [1], [1]);")          # self-loop
expect_error("[l, i] = sankey([1], [2], [-1]);")
print("phase 612 sankey: all tests passed")
