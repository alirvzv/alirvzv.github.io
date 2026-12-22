#!/usr/bin/env python3
"""Phase 921 tests: dataflow.  Reaching definitions, live
variables and available expressions (intersection), by hand."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["info"].data[0][0]


def rows(mat):
    return [[float(v) for v in r] for r in mat]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Forward union, chain 1->2->3, gen d1 in block1, d2 in block2.
info = run("[rounds, info] = dataflow([0 1 0;0 0 1;0 0 0], "
           "[1 0;0 1;0 0], [0 0;0 0;0 0]);")
assert rows(info["in"]) == [[0, 0], [1, 0], [1, 1]]
assert rows(info["out"]) == [[1, 0], [1, 1], [1, 1]]
# Kill: block2 kills d1, so block3 sees only d2.
info = run("[rounds, info] = dataflow([0 1 0;0 0 1;0 0 0], "
           "[1 0;0 1;0 0], [0 0;1 0;0 0]);")
assert rows(info["in"]) == [[0, 0], [1, 0], [0, 1]]
# Backward union (liveness): 1->2->3; use x in 3, def x in 2,
# use y in 2.  Facts [x y]: gen(use)=[0 0;0 1;1 0],
# kill(def)=[0 0;1 0;0 0].  IN3=[1 0], OUT2=[1 0],
# IN2=[0 1], OUT1=[0 1], IN1=[0 1].
info = run("[rounds, info] = dataflow([0 1 0;0 0 1;0 0 0], "
           "[0 0;0 1;1 0], [0 0;1 0;0 0], 'backward', 'union');")
assert rows(info["in"]) == [[0, 1], [0, 1], [1, 0]]
assert rows(info["out"]) == [[0, 1], [1, 0], [0, 0]]
# Forward intersection (available expressions): diamond
# 1->2,1->3,2->4,3->4; e1 generated in 2 only, e2 in both 2,3.
# IN4 = OUT2 & OUT3 = [0 1].
info = run("[rounds, info] = dataflow("
           "[0 1 1 0;0 0 0 1;0 0 0 1;0 0 0 0], "
           "[0 0;1 1;0 1;0 0], [0 0;0 0;0 0;0 0], "
           "'forward', 'intersection');")
assert rows(info["in"])[3] == [0, 1]
assert rows(info["in"])[0] == [0, 0]
# Loop reaching definitions: 1->2, 2->2, 2->3; d1 in 1, d2 in 2
# killing d1.  IN2 = OUT1 | OUT2 = [1 1] at fixpoint.
info = run("[rounds, info] = dataflow([0 1 0;0 1 1;0 0 0], "
           "[1 0;0 1;0 0], [0 0;1 0;0 0]);")
assert rows(info["in"]) == [[0, 0], [1, 1], [0, 1]]
assert rows(info["out"]) == [[1, 0], [0, 1], [0, 1]]
expect_error("[rounds, info] = dataflow([0 1;0 0], [1;0], [0;0], "
             "'sideways');")
expect_error("[rounds, info] = dataflow([0 1 0;0 0 1], "
             "[1;0], [0;0]);")
expect_error("[rounds, info] = dataflow([0 2;0 0], [1;0], [0;0]);")
print("phase 921 dataflow: all tests passed")
