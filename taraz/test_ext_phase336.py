#!/usr/bin/env python3
"""Phase 336 tests: bridges / articulationpoints /
biconnectedcomponents.  Hand-analysed graphs."""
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
# Path 1-2-3-4: every edge a bridge, cut vertices 2,3, tree.
path = "[0 1 0 0; 1 0 1 0; 0 1 0 1; 0 0 1 0]"
src = f"[E, info] = bridges({path}); "
assert val(src, "E").tolist() == [[1, 2], [2, 3], [3, 4]]; n += 1
assert bool(val(src + "x = info.IsTree;", "x")[0, 0]) is True; n += 1
assert val(f"v = articulationpoints({path});", "v").ravel().tolist() == \
    [2, 3]; n += 1
# Cycle C4: no bridges, no cut vertices, one biconnected component.
cyc = "[0 1 0 1; 1 0 1 0; 0 1 0 1; 1 0 1 0]"
assert val(f"[E, info] = bridges({cyc});", "E").shape == (0, 2); n += 1
assert val(f"v = articulationpoints({cyc});", "v").size == 0; n += 1
src3 = f"[comp, info] = biconnectedcomponents({cyc}); "
assert num(src3 + "x = info.NumComponents;") == 1; n += 1
assert bool(val(src3 + "x = info.IsBiconnected;", "x")[0, 0]) is True
n += 1
assert val(src3 + "x = comp{1};", "x").ravel().tolist() == [1, 2, 3, 4]
n += 1
# Triangle 1-2-3 with tail 2-4: bridge (2,4), cut vertex {2},
# components {1,2,3} and {2,4}.
g = "[0 1 1 0; 1 0 1 1; 1 1 0 0; 0 1 0 0]"
assert val(f"[E, i] = bridges({g});", "E").tolist() == [[2, 4]]; n += 1
assert val(f"v = articulationpoints({g});", "v").ravel().tolist() == [2]
n += 1
src6 = f"[comp, info] = biconnectedcomponents({g}); "
assert num(src6 + "x = info.NumComponents;") == 2; n += 1
assert val(src6 + "x = comp{1};", "x").ravel().tolist() == [1, 2, 3]
n += 1
assert val(src6 + "x = comp{2};", "x").ravel().tolist() == [2, 4]; n += 1
# Figure-eight: two triangles sharing vertex 1: cut {1}, no bridges,
# two components {1,2,3},{1,4,5}.
g2 = ("[0 1 1 1 1; 1 0 1 0 0; 1 1 0 0 0; 1 0 0 0 1; 1 0 0 1 0]")
assert val(f"v = articulationpoints({g2});", "v").ravel().tolist() == [1]
n += 1
assert val(f"[E, i] = bridges({g2});", "E").shape == (0, 2); n += 1
src9 = f"[comp, info] = biconnectedcomponents({g2}); "
assert num(src9 + "x = info.NumComponents;") == 2; n += 1
# Disconnected: edge 1-2 plus isolated 3: bridge (1,2), no cut
# vertex (removing 1 leaves {2},{3}: components 2 -> wait, removal
# of 1 does not increase count beyond... original 2 components,
# after removing 1: {2},{3} = 2, so not a cut vertex), components
# {1,2} and {3}.
g3 = "[0 1 0; 1 0 0; 0 0 0]"
assert val(f"[E, i] = bridges({g3});", "E").tolist() == [[1, 2]]; n += 1
assert val(f"v = articulationpoints({g3});", "v").size == 0; n += 1
src12 = f"[comp, info] = biconnectedcomponents({g3}); "
assert num(src12 + "x = info.NumComponents;") == 2; n += 1
assert val(src12 + "x = comp{2};", "x").ravel().tolist() == [3]; n += 1
# Complete graph K4: nothing fragile.
k4 = "[0 1 1 1; 1 0 1 1; 1 1 0 1; 1 1 1 0]"
assert val(f"[E, i] = bridges({k4});", "E").shape == (0, 2); n += 1
assert val(f"v = articulationpoints({k4});", "v").size == 0; n += 1
expect_error("[E, i] = bridges([0 1; 1 0; 0 0]);"); n += 1
expect_error("v = articulationpoints('x');"); n += 1
print(f"phase 336 bridges/articulation: {n} tests passed")
