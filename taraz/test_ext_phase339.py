#!/usr/bin/env python3
"""Phase 339 tests: floydwarshall / kshortestpaths / astarpath."""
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
# 1->2:3, 2->3:1, 1->3:10, 3->1:2. D = [[0,3,4],[3,0,1],[2,5,0]]
W = "[0 3 10; inf 0 1; 2 inf 0]"
src = f"[D, nxt, info] = floydwarshall({W}); "
assert np.allclose(val(src, "D"), [[0, 3, 4], [3, 0, 1], [2, 5, 0]])
n += 1
assert num(src + "x = nxt(1,3);") == 2; n += 1   # 1->2->3
assert num(src + "x = info.Diameter;") == 5; n += 1
# Negative edge, no negative cycle: 1->2:1, 2->3:-2, 1->3:4
# D(1,3) = -1.
src2 = "[D, nxt] = floydwarshall([0 1 4; inf 0 -2; inf inf 0]); "
assert num(src2 + "x = D(1,3);") == -1; n += 1
# Unreachable: D Inf, nxt 0.
src3 = "[D, nxt] = floydwarshall([0 1 inf; inf 0 inf; inf inf 0]); "
assert np.isinf(num(src3 + "x = D(1,3);")); n += 1
assert num(src3 + "x = nxt(1,3);") == 0; n += 1
expect_error("[D, n] = floydwarshall([0 1; -3 0]);"); n += 1
# K shortest: 1->2:1, 2->4:1, 1->3:1, 3->4:2, 1->4:5, 2->3:0.5
# paths 1-4: [1 2 4]=2, [1 2 3 4]=3.5, [1 3 4]=3 -> order 2,3,3.5,5
Wk = ("[0 1 1 5; inf 0 0.5 1; inf inf 0 2; inf inf inf 0]")
src4 = f"[paths, costs, info] = kshortestpaths({Wk}, 1, 4, 4); "
assert np.allclose(val(src4, "costs").ravel(), [2, 3, 3.5, 5]); n += 1
assert val(src4 + "x = paths{1};", "x").ravel().tolist() == [1, 2, 4]
n += 1
assert val(src4 + "x = paths{2};", "x").ravel().tolist() == [1, 3, 4]
n += 1
assert val(src4 + "x = paths{3};", "x").ravel().tolist() == [1, 2, 3, 4]
n += 1
assert num(src4 + "x = info.Found;") == 4; n += 1
# Asking for more than exist returns what exists (4).
src5 = f"[paths, costs, info] = kshortestpaths({Wk}, 1, 4, 10); "
assert num(src5 + "x = info.Found;") == 4; n += 1
# A* with exact heuristic on a line-with-detour graph:
# 1->2:1, 2->3:1, 3->4:1, 1->5:10, 5->4:10. h = [3 2 1 0 10].
Wa = ("[0 1 inf inf 10; inf 0 1 inf inf; inf inf 0 1 inf; "
      "inf inf inf 0 inf; inf inf inf 10 0]")
src6 = f"[dist, path, info] = astarpath({Wa}, 1, 4, [3 2 1 0 10]); "
assert num(src6 + "x = dist;") == 3; n += 1
assert val(src6, "path").ravel().tolist() == [1, 2, 3, 4]; n += 1
# Exact heuristic expands only path nodes (4), Dijkstra (h=0)
# expands 5? Dijkstra pops 1,2,3,4 (dist 0,1,2,3) before 5 (10):
# also 4. Use graph where detour is cheap to enter: 1->5:0.5.
Wa2 = ("[0 1 inf inf 0.5; inf 0 1 inf inf; inf inf 0 1 inf; "
       "inf inf inf 0 inf; inf inf inf 10 0]")
src7 = f"[dist, path, info] = astarpath({Wa2}, 1, 4); "
assert num(src7 + "x = info.ExpandedNodes;") == 5; n += 1
src8 = f"[dist, path, info] = astarpath({Wa2}, 1, 4, [3 2 1 0 10]); "
assert num(src8 + "x = info.ExpandedNodes;") == 4; n += 1
assert num(src8 + "x = dist;") == 3; n += 1
expect_error("[p, c] = kshortestpaths([0 -1; inf 0], 1, 2, 1);"); n += 1
expect_error("[d, p] = astarpath([0 inf; inf 0], 1, 2);"); n += 1
expect_error("[d, p] = astarpath([0 1; inf 0], 1, 2, [1]);"); n += 1
print(f"phase 339 floyd/yen/astar: {n} tests passed")
