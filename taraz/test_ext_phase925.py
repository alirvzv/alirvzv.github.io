#!/usr/bin/env python3
"""Phase 925 tests: markandsweep.  Reachable cycle kept,
unreachable cycle swept, compaction addresses by hand."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    live = [float(v) for v in env["live"][0]]
    return live, env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# 1->2->3->2 (reachable cycle), 4->4 self-loop unreachable.
live, info = run("[live, info] = markandsweep("
                 "[0 1 0 0;0 0 1 0;0 1 0 0;0 0 0 1], 1, "
                 "[10 20 30 40]);")
assert live == [1, 1, 1, 0]
assert [float(v) for v in info["freed"][0]] == [4]
assert float(info["liveBytes"][0, 0]) == 60
assert float(info["freedBytes"][0, 0]) == 40
assert [float(v) for v in info["addresses"][0]] == [0, 10, 30, -1]
# Unreachable 2-cycle 3<->4 swept despite mutual references.
live, info = run("[live, info] = markandsweep("
                 "[0 1 0 0;0 0 0 0;0 0 0 1;0 0 1 0], [1]);")
assert live == [1, 1, 0, 0]
assert float(info["nFreed"][0, 0]) == 2
# No roots: everything swept.
live, info = run("[live, info] = markandsweep([0 1;1 0], []);")
assert live == [0, 0]
assert float(info["nLive"][0, 0]) == 0
# Two roots sharing a child; compaction keeps order, dead gap
# in the middle: sizes 5,7,11,13 with 2 dead.
live, info = run("[live, info] = markandsweep("
                 "[0 0 0 1;0 0 0 0;0 0 0 1;0 0 0 0], [1 3], "
                 "[5 7 11 13]);")
assert live == [1, 0, 1, 1]
assert [float(v) for v in info["addresses"][0]] == [0, -1, 5, 16]
assert float(info["liveBytes"][0, 0]) == 29
expect_error("[live, info] = markandsweep([0 1;0 0], 3);")
expect_error("[live, info] = markandsweep([0 1;0 0], 1, [1]);")
expect_error("[live, info] = markandsweep([0 2;0 0], 1);")
print("phase 925 markandsweep: all tests passed")
