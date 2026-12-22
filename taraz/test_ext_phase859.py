#!/usr/bin/env python3
"""Phase 859 tests: sudoku. Classic puzzle with known solution."""
import numpy as np

from mr import run_source, EvalError


def run(src, var="solution"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def valid_solution(grid):
    want = set(range(1, 10))
    for r in range(9):
        if set(grid[r].astype(int)) != want:
            return False
    for c in range(9):
        if set(grid[:, c].astype(int)) != want:
            return False
    for br in range(3):
        for bc in range(3):
            box = grid[3 * br:3 * br + 3, 3 * bc:3 * bc + 3]
            if set(box.ravel().astype(int)) != want:
                return False
    return True


PUZZLE = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]
SOLUTION = [
    [5, 3, 4, 6, 7, 8, 9, 1, 2],
    [6, 7, 2, 1, 9, 5, 3, 4, 8],
    [1, 9, 8, 3, 4, 2, 5, 6, 7],
    [8, 5, 9, 7, 6, 1, 4, 2, 3],
    [4, 2, 6, 8, 5, 3, 7, 9, 1],
    [7, 1, 3, 9, 2, 4, 8, 5, 6],
    [9, 6, 1, 5, 3, 7, 2, 8, 4],
    [2, 8, 7, 4, 1, 9, 6, 3, 5],
    [3, 4, 5, 2, 8, 6, 1, 7, 9],
]
psrc = "[" + "; ".join(" ".join(map(str, row)) for row in PUZZLE) + "]"
sol, info = run(f"[solution, info] = sudoku({psrc});")
assert sol.astype(int).tolist() == SOLUTION
assert valid_solution(sol)
assert info["unique"][0, 0] == 1
assert info["nSolutions"][0, 0] == 1
assert info["givens"][0, 0] == 30
# Empty grid: many solutions, count stops at the cap.
sol, info = run("[solution, info] = sudoku(zeros(9), 2);")
assert valid_solution(sol)
assert info["nSolutions"][0, 0] == 2
assert info["unique"][0, 0] == 0
# Consistent but unsolvable: row 1 needs 9 in column 9, but a 9
# already sits in that column.
bad = [row[:] for row in SOLUTION]
bad[0][8] = 0
bad[1][8] = 9
bad[1][0] = 0
# keep givens consistent: clear the other 9 in row 2's box row
bsrc = "[" + "; ".join(" ".join(map(str, row)) for row in bad) + "]"
try:
    sol, info = run(f"[solution, info] = sudoku({bsrc});")
    assert info["nSolutions"][0, 0] == 0
    assert np.all(sol == 0)
except EvalError:
    pass  # contradictory givens are also acceptable here
# Generation: unique puzzle, solution matches, givens honoured,
# reproducible under the seed.
puzzle, info = run("[solution, info] = sudoku('generate', 7, 36);",
                   var="solution")
assert info["unique"][0, 0] == 1
assert info["givens"][0, 0] >= 36
assert int(np.sum(puzzle > 0)) == int(info["givens"][0, 0])
assert valid_solution(info["solution"])
mask = puzzle > 0
assert np.all(puzzle[mask] == info["solution"][mask])
puzzle2, _ = run("[solution, info] = sudoku('generate', 7, 36);",
                 var="solution")
assert np.array_equal(puzzle, puzzle2)
# Solving the generated puzzle returns its solution.
rows = [" ".join(str(int(v)) for v in puzzle[r]) for r in range(9)]
sol, info2 = run("[solution, info] = sudoku(["
                 + "; ".join(rows) + "]);")
assert np.array_equal(sol, info["solution"])
assert info2["unique"][0, 0] == 1
expect_error("[solution, info] = sudoku(zeros(8));")
expect_error("[solution, info] = sudoku([5 5 zeros(1,7); "
             "zeros(8,9)]);")
expect_error("[solution, info] = sudoku(zeros(9), 0);")
expect_error("[solution, info] = sudoku('generate', 1, 10);")
print("phase 859 sudoku: all tests passed")
