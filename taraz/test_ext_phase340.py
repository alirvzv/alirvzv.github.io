#!/usr/bin/env python3
"""Phase 340 tests: stoerWagner / gomoryHu / disjointPaths."""
import itertools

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
# Triangle caps 3,1,2: cuts isolating node1: 3+1=4, node2: 3+2=5,
# node3: 1+2=3 -> global min 3, side {3}.
src = "[value, A, B, info] = stoerWagner([0 3 1; 3 0 2; 1 2 0]); "
assert num(src + "x = value;") == 3; n += 1
sides = sorted([val(src, "A").ravel().tolist(),
                val(src, "B").ravel().tolist()], key=len)
assert sides[0] == [3] and sides[1] == [1, 2]; n += 1
# Two triangles joined by one bridge cap 1 (internal caps 10):
# global min cut = 1 separating {1,2,3} | {4,5,6}.
C = np.zeros((6, 6))
for i, j in itertools.combinations(range(3), 2):
    C[i, j] = C[j, i] = 10
for i, j in itertools.combinations(range(3, 6), 2):
    C[i, j] = C[j, i] = 10
C[2, 3] = C[3, 2] = 1
mat = "[" + "; ".join(" ".join(str(int(x)) for x in row) for row in C) + "]"
src2 = f"[value, A, B] = stoerWagner({mat}); "
assert num(src2 + "x = value;") == 1; n += 1
sides2 = sorted([val(src2, "A").ravel().tolist(),
                 val(src2, "B").ravel().tolist()])
assert sides2 == [[1, 2, 3], [4, 5, 6]]; n += 1
# gomoryHu on the triangle: lambda12: cuts {1}|{2,3}=4,
# {1,3}|{2}=5 -> 4. lambda13: {1}|=4, {1,2}|{3}=3 -> 3.
# lambda23: {2}|=5, {1,2}|{3}=3 -> 3. Max spanning tree of the
# pairwise values picks edges 4 and 3; path minima then reproduce
# every lambda (e.g. the pair joined only through both edges has
# min(4,3)=3).
src3 = "[T, info] = gomoryHu([0 3 1; 3 0 2; 1 2 0]); "
T = val(src3, "T")
assert np.count_nonzero(np.triu(T)) == 2; n += 1
assert sorted(T[np.triu_indices(3, 1)][T[np.triu_indices(3, 1)] > 0]
              .tolist()) == [3, 4]; n += 1
assert num(src3 + "x = info.MinPairCut;") == 3; n += 1
# gomoryHu on two-triangles graph: within-triangle mincut 20,
# across bridge 1. Tree: 5 edges, exactly one of weight 1 joining
# the halves, rest 20. Min pair cut 1.
src4 = f"[T, info] = gomoryHu({mat}); "
T4 = val(src4, "T")
w4 = sorted(T4[np.triu_indices(6, 1)][T4[np.triu_indices(6, 1)] > 0]
            .tolist())
assert w4 == [1, 20, 20, 20, 20]; n += 1
assert num(src4 + "x = info.MinPairCut;") == 1; n += 1
# disjointPaths edge mode: diamond 1->2,1->3,2->4,3->4 plus 2->3:
# two edge-disjoint paths.
D = "[0 1 1 0; 0 0 1 1; 0 0 0 1; 0 0 0 0]"
src5 = f"[k, paths, info] = disjointPaths({D}, 1, 4, 'edge'); "
assert num(src5 + "x = k;") == 2; n += 1
p1 = val(src5 + "x = paths{1};", "x").ravel().tolist()
p2 = val(src5 + "x = paths{2};", "x").ravel().tolist()
assert p1[0] == 1 and p1[-1] == 4 and p2[0] == 1 and p2[-1] == 4
n += 1
e1 = set(zip(p1, p1[1:])); e2 = set(zip(p2, p2[1:]))
assert not (e1 & e2); n += 1
# Vertex mode on 1->2, 2->3, 2->4, 1->4... build: paths must share
# vertex 2: 1->2->4 and 1->3->2->4? 1->3,3->2,2->4 and direct
# 1->2->4: edge-disjoint? edges differ except 2->4 shared. Use:
# 1->2,2->5,1->3,3->2,2->4,4->5: edge-disjoint 2 paths
# (1-2-5 and 1-3-2-4-5) share vertex 2; vertex-disjoint only 1.
D2 = ("[0 1 1 0 0; 0 0 0 1 1; 0 1 0 0 0; 0 0 0 0 1; 0 0 0 0 0]")
src6 = f"[k, paths] = disjointPaths({D2}, 1, 5, 'edge'); "
assert num(src6 + "x = k;") == 2; n += 1
src7 = f"[k, paths] = disjointPaths({D2}, 1, 5, 'vertex'); "
assert num(src7 + "x = k;") == 1; n += 1
# No path: k = 0.
src8 = "[k, paths] = disjointPaths([0 0; 1 0], 1, 2); "
assert num(src8 + "x = k;") == 0; n += 1
expect_error("[v, A, B] = stoerWagner([0 1 2; 0 0 1; 2 1 0]);"); n += 1
expect_error("[k, p] = disjointPaths([0 1; 0 0], 1, 1);"); n += 1
expect_error("[T, i] = gomoryHu([0 -1; -1 0]);"); n += 1
print(f"phase 340 stoerwagner/gomoryhu/disjoint: {n} tests passed")
