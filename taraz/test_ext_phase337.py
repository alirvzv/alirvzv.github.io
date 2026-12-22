#!/usr/bin/env python3
"""Phase 337 tests: secondmst / maxspantree / boruvka."""
import numpy as np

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


n = 0
# Triangle 1-2:1, 2-3:1, 1-3:2. MST=2, second-best swaps in the
# 2-edge for a 1-edge: total 3, increase 1.
src = "[T, total, edges, info] = secondmst([0 1 2; 1 0 1; 2 1 0]); "
assert num(src + "x = total;") == 3; n += 1
assert num(src + "x = info.MstWeight;") == 2; n += 1
assert num(src + "x = info.WeightIncrease;") == 1; n += 1
assert val(src + "x = info.SwapIn;", "x").tolist() == [[1, 3, 2]]
n += 1
assert val(src, "edges").shape == (2, 3); n += 1
# Square cycle weights 1,2,3,4 plus diagonal 10: MST 1+2+3=6
# (edges 12,23,34); best swap: non-tree 4-edge (4,1) replaces max
# on path 4-3-2-1 which is 3 -> total 7. Diagonal 10 worse.
W = ("[0 1 inf 4 10; 1 0 2 inf inf; inf 2 0 3 inf; "
     "4 inf 3 0 inf; 10 inf inf inf 0]")
# node5 only via weight10 to node1: MST = 6+10=16, second = 17.
src2 = f"[T, total, edges, info] = secondmst({W}); "
assert num(src2 + "x = info.MstWeight;") == 16; n += 1
assert num(src2 + "x = total;") == 17; n += 1
# Equal-weight alternative: square all ones, MST 3, second also 3
# with increase 0 (different edge set).
src3 = ("[T, total, edges, info] = secondmst("
        "[0 1 inf 1; 1 0 1 inf; inf 1 0 1; 1 inf 1 0]); ")
assert num(src3 + "x = total;") == 3; n += 1
assert num(src3 + "x = info.WeightIncrease;") == 0; n += 1
# maxspantree triangle above: edges 2 and 1 -> total 3.
src4 = "[T, total, edges, info] = maxspantree([0 1 2; 1 0 1; 2 1 0]); "
assert num(src4 + "x = total;") == 3; n += 1
assert sorted(val(src4, "edges")[:, 2].tolist()) == [1, 2]; n += 1
# maxspantree forest: two disjoint edges weights 5 and 7 -> 12.
src5 = ("[T, total, edges, info] = maxspantree("
        "[0 5 inf inf; 5 0 inf inf; inf inf 0 7; inf inf 7 0]); ")
assert num(src5 + "x = total;") == 12; n += 1
assert num(src5 + "x = info.NumComponents;") == 2; n += 1
assert bool(val(src5 + "x = info.IsForest;", "x")[0, 0]) is True; n += 1
# boruvka matches Kruskal MST weight on the 5-node graph: 16.
src6 = f"[T, total, edges, info] = boruvka({W}); "
assert num(src6 + "x = total;") == 16; n += 1
assert val(src6, "edges").shape == (4, 3); n += 1
assert 1 <= num(src6 + "x = info.NumPhases;") <= 3; n += 1
# boruvka path graph weights 3,1,2: MST 6.
src7 = ("[T, total] = boruvka("
        "[0 3 inf inf; 3 0 1 inf; inf 1 0 2; inf inf 2 0]); ")
assert num(src7 + "x = total;") == 6; n += 1
# Zero-weight edge is real: MST uses it.
src8 = "[T, total] = boruvka([0 0 5; 0 0 1; 5 1 0]); "
assert num(src8 + "x = total;") == 1; n += 1
expect_error("[T, t] = secondmst([0 1 inf; 1 0 inf; inf inf 0]);")
expect_error("[T, t] = secondmst([0 1 inf; 1 0 1; inf 1 0]);")
expect_error("[T, t] = maxspantree([0 1 9; 1 0 1; 2 1 0]);")
n += 3
print(f"phase 337 secondmst/maxspantree/boruvka: {n} tests passed")
