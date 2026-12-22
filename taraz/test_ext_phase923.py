#!/usr/bin/env python3
"""Phase 923 tests: regalloc.  Path, triangle spill, star and
validity of the coloring checked independently here."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    colors = [float(v) for v in env["colors"][0]]
    return colors, env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def valid(colors, edges):
    return all(colors[i] == 0 or colors[j] == 0
               or colors[i] != colors[j] for i, j in edges)


# Path 1-2-3 with K=2: bipartite, colors 1 2 1, no spill.
colors, info = run("[colors, info] = regalloc("
                   "[0 1 0;1 0 1;0 1 0], 2);")
assert colors == [1, 2, 1]
assert float(info["nSpills"][0, 0]) == 0
# Triangle with K=2: every degree 2, one spill (lowest index
# among max degree), the other two get distinct registers.
colors, info = run("[colors, info] = regalloc("
                   "[0 1 1;1 0 1;1 1 0], 2);")
assert float(info["nSpills"][0, 0]) == 1
assert colors.count(0) == 1
assert valid(colors, [(0, 1), (1, 2), (0, 2)])
assert sorted(c for c in colors if c > 0) == [1, 2]
# Triangle with K=3: all colored distinctly.
colors, info = run("[colors, info] = regalloc("
                   "[0 1 1;1 0 1;1 1 0], 3);")
assert sorted(colors) == [1, 2, 3]
assert float(info["nSpills"][0, 0]) == 0
# Star: centre 1 joined to 2,3,4; K=2 suffices (centre one
# register, leaves the other).
colors, info = run("[colors, info] = regalloc("
                   "[0 1 1 1;1 0 0 0;1 0 0 0;1 0 0 0], 2);")
assert float(info["nSpills"][0, 0]) == 0
assert colors[1] == colors[2] == colors[3] != colors[0]
# K4 clique with K=2: two spills, two colored.
colors, info = run("[colors, info] = regalloc("
                   "[0 1 1 1;1 0 1 1;1 1 0 1;1 1 1 0], 2);")
assert float(info["nSpills"][0, 0]) == 2
assert sorted(c for c in colors if c > 0) == [1, 2]
# No interference: everything in register 1.
colors, info = run("[colors, info] = regalloc(zeros(3), 1);")
assert colors == [1, 1, 1]
expect_error("[colors, info] = regalloc([0 1;0 0], 2);")
expect_error("[colors, info] = regalloc([1 0;0 0], 2);")
expect_error("[colors, info] = regalloc([0 1;1 0], 0);")
print("phase 923 regalloc: all tests passed")
