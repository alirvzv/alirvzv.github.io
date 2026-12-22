#!/usr/bin/env python3
"""Phase 860 tests: maze.

Independent checks: wall symmetry, spanning-tree passage count,
path adjacency with no wall crossing, BFS shortest length
recomputed in the test.
"""
from collections import deque

import numpy as np

from mr import run_source, EvalError


def run(src, var="grid"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


DIRS = [(-1, 0, 1), (0, 1, 2), (1, 0, 4), (0, -1, 8)]


def check_maze(grid, info):
    rows, cols = grid.shape
    g = grid.astype(int)
    # Wall symmetry between neighbours and closed border.
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                assert bool(g[r, c] & 2) == bool(g[r, c + 1] & 8)
            if r + 1 < rows:
                assert bool(g[r, c] & 4) == bool(g[r + 1, c] & 1)
    assert all(g[0, c] & 1 for c in range(cols))
    assert all(g[rows - 1, c] & 4 for c in range(cols))
    assert all(g[r, 0] & 8 for r in range(rows))
    assert all(g[r, cols - 1] & 2 for r in range(rows))
    # Perfect maze: passages = cells - 1.
    passages = sum(1 for r in range(rows) for c in range(cols)
                   if c + 1 < cols and not g[r, c] & 2) \
        + sum(1 for r in range(rows) for c in range(cols)
              if r + 1 < rows and not g[r, c] & 4)
    assert passages == rows * cols - 1
    assert info["passages"][0, 0] == passages
    assert info["perfect"][0, 0] == 1
    # Path: starts (1,1), ends at goal, steps legal, shortest.
    path = [(int(r) - 1, int(c) - 1) for r, c in info["path"]]
    assert path[0] == (0, 0) and path[-1] == (rows - 1, cols - 1)
    for (r, c), (nr, nc) in zip(path, path[1:]):
        step = (nr - r, nc - c)
        bit = {(dr, dc): b for dr, dc, b in DIRS}[step]
        assert not g[r, c] & bit
    dist = {(0, 0): 0}
    queue = deque([(0, 0)])
    while queue:
        r, c = queue.popleft()
        for dr, dc, bit in DIRS:
            if g[r, c] & bit:
                continue
            nxt = (r + dr, c + dc)
            if 0 <= nxt[0] < rows and 0 <= nxt[1] < cols \
                    and nxt not in dist:
                dist[nxt] = dist[(r, c)] + 1
                queue.append(nxt)
    assert len(dist) == rows * cols  # all cells reachable
    assert info["pathLength"][0, 0] == dist[(rows - 1, cols - 1)]
    assert len(path) - 1 == dist[(rows - 1, cols - 1)]
    assert info["pathLength"][0, 0] >= rows + cols - 2


for algo in ("backtracker", "prim"):
    grid, info = run(f"[grid, info] = maze(12, 16, 7, '{algo}');")
    assert grid.shape == (12, 16)
    check_maze(grid, info)
    assert info["algorithm"] == algo
    lines = [row[0] for row in info["ascii"].data]
    assert len(lines) == 25
    assert any("*" in line for line in lines)
# Deterministic under the seed; different seed differs.
g1, _ = run("[grid, info] = maze(10, 10, 3);")
g2, _ = run("[grid, info] = maze(10, 10, 3);")
g3, _ = run("[grid, info] = maze(10, 10, 4);")
assert np.array_equal(g1, g2)
assert not np.array_equal(g1, g3)
# Solve mode on a generated grid returns the same path length.
rows = [" ".join(str(int(v)) for v in g1[r]) for r in range(10)]
_, info_solve = run("[grid, info] = maze([" + "; ".join(rows)
                    + "], 'solve');")
_, info_gen = run("[grid, info] = maze(10, 10, 3);")
assert info_solve["pathLength"][0, 0] \
    == info_gen["pathLength"][0, 0]
# Fully walled grid has no path.
expect_error("[grid, info] = maze(15*ones(3), 'solve');")
expect_error("[grid, info] = maze(1, 10);")
expect_error("[grid, info] = maze(10, 10, 1, 'kruskal');")
expect_error("[grid, info] = maze([0 99; 0 0], 'solve');")
print("phase 860 maze: all tests passed")
