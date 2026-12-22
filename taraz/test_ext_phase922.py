#!/usr/bin/env python3
"""Phase 922 tests: ssabuild.  Diamond and loop CFGs worked by
hand: dominators, DF, phi placement, unreachable block."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["nPhi"][0, 0]), env["info"].data[0][0]


def rows(mat):
    return [[float(v) for v in r] for r in mat]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Diamond 1->2,1->3,2->4,3->4; x defined in 2 and 3: phi at 4.
# idom = [0 1 1 1]; DF(2)=DF(3)={4}, DF(1)=DF(4)={}.
nphi, info = run("[nPhi, info] = ssabuild("
                 "[0 1 1 0;0 0 0 1;0 0 0 1;0 0 0 0], [0;1;1;0]);")
assert nphi == 1
assert rows(info["phi"]) == [[0], [0], [0], [1]]
assert [float(v) for v in info["idom"][0]] == [0, 1, 1, 1]
assert rows(info["df"]) == [[0, 0, 0, 0], [0, 0, 0, 1],
                            [0, 0, 0, 1], [0, 0, 0, 0]]
assert rows(info["dom"]) == [[1, 0, 0, 0], [1, 1, 0, 0],
                             [1, 0, 1, 0], [1, 0, 0, 1]]
# Loop 1->2, 2->3, 3->2, 2->4; x defined in 1 and 3.
# Header 2 has preds 1,3; idom=[0 1 2 2]; DF(3)={2}: phi at 2.
nphi, info = run("[nPhi, info] = ssabuild("
                 "[0 1 0 0;0 0 1 1;0 1 0 0;0 0 0 0], [1;0;1;0]);")
assert nphi == 1
assert rows(info["phi"]) == [[0], [1], [0], [0]]
assert [float(v) for v in info["idom"][0]] == [0, 1, 2, 2]
# Two variables: x as in diamond, y defined only in block 1
# (dominates everything): no phi for y.
nphi, info = run("[nPhi, info] = ssabuild("
                 "[0 1 1 0;0 0 0 1;0 0 0 1;0 0 0 0], "
                 "[0 1;1 0;1 0;0 0]);")
assert nphi == 1
assert rows(info["phi"]) == [[0, 0], [0, 0], [0, 0], [1, 0]]
# Nested: 1->2,2->3,2->4,3->5,4->5,5->6,1->6; x defined in
# 3,4 and 1.  Phi at 5 (join of 3,4); DF(5)={6} so iterated
# placement also puts a phi at 6.
nphi, info = run("[nPhi, info] = ssabuild("
                 "[0 1 0 0 0 1;0 0 1 1 0 0;0 0 0 0 1 0;"
                 "0 0 0 0 1 0;0 0 0 0 0 1;0 0 0 0 0 0], "
                 "[1;0;1;1;0;0]);")
assert rows(info["phi"]) == [[0], [0], [0], [0], [1], [1]]
assert nphi == 2
# Unreachable block 3: idom 0, reachable 0, its def ignored.
nphi, info = run("[nPhi, info] = ssabuild([0 1 0;0 0 0;0 1 0], "
                 "[1;0;1]);")
assert [float(v) for v in info["idom"][0]] == [0, 1, 0]
assert [float(v) for v in info["reachable"][0]] == [1, 1, 0]
assert nphi == 0
expect_error("[nPhi, info] = ssabuild([0 1;0 0], [1;0;1]);")
expect_error("[nPhi, info] = ssabuild([0 1 0;0 0 1], [1;0]);")
print("phase 922 ssabuild: all tests passed")
