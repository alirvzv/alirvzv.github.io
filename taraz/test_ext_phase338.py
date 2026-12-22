#!/usr/bin/env python3
"""Phase 338 tests: daglongestpath / isdag / reachability."""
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
# W: 1->2 (3), 1->3 (1), 2->3 (2): longest 1-2-3 = 5.
W = "[inf 3 1; inf inf 2; inf inf inf]"
src = f"[dist, path, info] = daglongestpath({W}); "
assert num(src + "x = dist;") == 5; n += 1
assert val(src, "path").ravel().tolist() == [1, 2, 3]; n += 1
src2 = f"[dist, path] = daglongestpath({W}, 1, 3); "
assert num(src2 + "x = dist;") == 5; n += 1
# Negative weights: 1->2 (-5), 2->3 (10), 1->3 (1): via 2 gives 5.
W2 = "[inf -5 1; inf inf 10; inf inf inf]"
src3 = f"[dist, path] = daglongestpath({W2}, 1, 3); "
assert num(src3 + "x = dist;") == 5; n += 1
assert val(src3, "path").ravel().tolist() == [1, 2, 3]; n += 1
# Diamond: 1->2 (1), 1->3 (4), 2->4 (4), 3->4 (1), 1->4 (2):
# both middle routes give 5.
W3 = ("[inf 1 4 2; inf inf inf 4; inf inf inf 1; "
      "inf inf inf inf]")
src4 = f"[dist, path, info] = daglongestpath({W3}); "
assert num(src4 + "x = dist;") == 5; n += 1
assert num(src4 + "x = info.PathLength;") == 2; n += 1
# Single node: dist 0 path [1].
src5 = "[dist, path] = daglongestpath(inf); "
assert num(src5 + "x = dist;") == 0; n += 1
assert val(src5, "path").ravel().tolist() == [1]; n += 1
# isdag true/false with explicit cycle.
src6 = "[tf, cyc] = isdag([0 1 1; 0 0 1; 0 0 0]); "
assert bool(val(src6, "tf")[0, 0]) is True; n += 1
assert val(src6, "cyc").size == 0; n += 1
src7 = "[tf, cyc] = isdag([0 1 0; 0 0 1; 1 0 0]); "
assert bool(val(src7, "tf")[0, 0]) is False; n += 1
cyc = val(src7, "cyc").ravel().tolist()
assert cyc[0] == cyc[-1] and len(cyc) == 4; n += 1
assert sorted(set(cyc)) == [1, 2, 3]; n += 1
# Self-loop is a cycle.
src8 = "[tf, cyc] = isdag([1 0; 0 0]); "
assert bool(val(src8, "tf")[0, 0]) is False; n += 1
# reachability path 1->2->3: upper triangular true.
src9 = "[R, info] = reachability([0 1 0; 0 0 1; 0 0 0]); "
assert val(src9, "R").tolist() == [[True, True, True],
                                   [False, True, True],
                                   [False, False, True]]; n += 1
assert num(src9 + "x = info.NumReachablePairs;") == 6; n += 1
assert bool(val(src9 + "x = info.IsStronglyConnected;", "x")[0, 0]) \
    is False; n += 1
# Cycle 1->2->3->1: all reach all.
src10 = "[R, info] = reachability([0 1 0; 0 0 1; 1 0 0]); "
assert np.all(val(src10, "R")); n += 1
assert bool(val(src10 + "x = info.IsStronglyConnected;", "x")[0, 0]) \
    is True; n += 1
expect_error("[d, p] = daglongestpath([inf 1; 1 inf]);"); n += 1
expect_error(f"[d, p] = daglongestpath({W}, 3, 1);"); n += 1
expect_error("[R, i] = reachability([0 1; 1]);"); n += 1
print(f"phase 338 daglongestpath/isdag/reachability: {n} tests passed")
