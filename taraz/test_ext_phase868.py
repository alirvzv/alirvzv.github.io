#!/usr/bin/env python3
"""Phase 868 tests: puzzle15.

Returned move sequences are replayed here tile by tile and must
reach the goal; optimal lengths for the small boards are known
by construction (scrambles with no shorter solution, checked by
Manhattan lower bound where tight).
"""
import random

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [int(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def replay(board, moves, size):
    state = list(board)
    for tile in moves:
        blank = state.index(0)
        pos = state.index(tile)
        assert abs(blank // size - pos // size) \
            + abs(blank % size - pos % size) == 1, (tile, state)
        state[blank], state[pos] = state[pos], state[blank]
    return state

GOAL15 = list(range(1, 16)) + [0]
# Already solved.
moves, info = run(
    "[moves, info] = puzzle15([1 2 3 4 5 6 7 8 9 10 11 12 13 14 "
    "15 0]);", "moves")
assert row(moves) == []
assert field(info, "solvable") == 1
assert field(info, "optimalLength") == 0
assert field(info, "manhattan") == 0
# One move away.
board = list(range(1, 15)) + [0, 15]
moves, info = run(
    "[moves, info] = puzzle15([" + " ".join(map(str, board)) + "]);",
    "moves")
assert row(moves) == [15]
assert field(info, "manhattan") == 1
# The classic unsolvable board: 14 and 15 swapped.
board = list(range(1, 14)) + [15, 14, 0]
moves, info = run(
    "[moves, info] = puzzle15([" + " ".join(map(str, board)) + "]);",
    "moves")
assert row(moves) == []
assert field(info, "solvable") == 0
assert field(info, "optimalLength") == -1
assert field(info, "inversions") == 1
# 8-puzzle with a linear conflict: [2 1 3; 4 5 6; 7 8 0] has
# Manhattan 2 and one row conflict, so h = 4; the true optimum
# is 4?  No -- parity: one inversion on a 3-wide board is
# unsolvable.  Use [2 3 1; 4 5 6; 7 8 0]: inversions 2, solvable,
# Manhattan = 2+1+2 = ... tile1: |0-0|+|2-0| = 2, tile2: 1,
# tile3: 1, total 4, and 4 moves suffice (1,3,2 cycle via blank
# excursions is longer; A* decides) -- replay and bound instead.
board = [2, 3, 1, 4, 5, 6, 7, 8, 0]
moves, info = run(
    "[moves, info] = puzzle15([2 3 1 4 5 6 7 8 0]);", "moves")
assert field(info, "solvable") == 1
assert field(info, "manhattan") == 4
assert replay(board, row(moves), 3) == list(range(1, 9)) + [0]
assert field(info, "optimalLength") == len(row(moves))
assert len(row(moves)) % 2 == 0      # blank returns to its color
# Scrambled 15-puzzle: 14 random non-backtracking slides from
# the goal (seeded); the optimum is at most 14, same parity,
# and replaying the answer must solve the board.
rng = random.Random(868)
state = list(GOAL15)
previous = None
for _ in range(14):
    blank = state.index(0)
    r, c = divmod(blank, 4)
    options = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 4 and 0 <= nc < 4:
            tile = state[nr * 4 + nc]
            if tile != previous:
                options.append(tile)
    tile = rng.choice(options)
    pos = state.index(tile)
    state[blank], state[pos] = state[pos], state[blank]
    previous = tile
moves, info = run(
    "[moves, info] = puzzle15([" + " ".join(map(str, state)) + "]);",
    "moves")
got = row(moves)
assert replay(state, got, 4) == GOAL15
assert len(got) <= 14
assert len(got) % 2 == 14 % 2
assert field(info, "optimalLength") == len(got)
assert field(info, "manhattan") <= len(got)
expect_error("[moves, info] = puzzle15([1 2 3 4]);")
expect_error(
    "[moves, info] = puzzle15([1 1 3 4 5 6 7 8 9]);")
print("phase 868 puzzle15: all tests passed")
