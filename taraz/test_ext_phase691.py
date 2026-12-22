#!/usr/bin/env python3
"""Phase 691 tests: mcts. Hand-computed tree values."""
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

# Leaves [0 0 10 0]: left subtree pays 0 surely, right pays 10 half
# the rollouts but UCT concentrates on the 10 leaf: action 2, q2 -> 10.
src = "[act, q, info] = mcts([0 0 10 0], 4000, 'Seed', 1); "
assert num(src + "x = act;") == 2
assert num(src + "x = q(1);") == 0
assert num(src + "x = q(2);") > 8
vis = val(src + "x = info.visits;", "x").ravel()
assert vis[1] > vis[0] and abs(vis.sum() - 4000) < 1e-9
path = val(src + "x = info.bestPath;", "x").ravel()
assert list(path) == [2, 1], path
# Adversarial minimax by hand: leaves [3 5 2 9]; min nodes give
# left=3, right=2, root max picks left.
src2 = ("[act, q] = mcts([3 5 2 9], 6000, 'Adversarial', true, "
        "'Seed', 1); ")
assert num(src2 + "x = act;") == 1
assert abs(num(src2 + "x = q(1);") - 3) < 0.6
# Deeper tree, one big leaf in the left half.
src3 = "[act, q, info] = mcts([0 0 0 40 0 0 0 0], 6000, 'Seed', 3); "
assert num(src3 + "x = act;") == 1
assert num(src3 + "x = info.depth;") == 3
expect_error("mcts([1 2 3], 100);")
expect_error("mcts([1 2], 0);")
expect_error("mcts([1 2], 100, 'Explore', -1);")
print("phase 691 mcts: all tests passed")
