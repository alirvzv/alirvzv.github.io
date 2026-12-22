#!/usr/bin/env python3
"""Phase 727 tests: formation. Hand-computed expected values."""
import math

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


# Already in formation, leader moving at (1,0) for 10 s: the whole
# formation translates exactly, error stays zero.
src = ("[pos, info] = formation([0 0; 1 0; 0 1], [0 0; 1 0; 0 1], "
       "'LeaderVelocity', [1 0]); ")
assert num(src + "x = info.finalError;") < 1e-9
assert abs(num(src + "x = pos(2,1);") - 11) < 1e-9
# Complete graph on 4 agents: algebraic connectivity = 4.
src2 = ("[pos, info] = formation([0 0; 1 0; 0 1; 1 1], "
        "[0.5 0.5; 2 0; 0 2; 2 2]); ")
assert abs(num(src2 + "x = info.algebraicConnectivity;") - 4) < 1e-9
assert num(src2 + "x = info.finalError;") < 1e-3
# Path graph 1-2-3: Laplacian eigenvalues 0, 1, 3.
src3 = ("[pos, info] = formation([0 0; 1 0; 2 0], [0 1; 1 1; 2 1], "
        "'Adjacency', [0 1 0; 1 0 1; 0 1 0]); ")
assert abs(num(src3 + "x = info.algebraicConnectivity;") - 1) < 1e-9
# Path graph converges slower than the complete graph.
assert num(src3 + "x = info.finalError;") < 0.01
# Disconnected graph, only agent 1 pinned: connectivity zero and
# the unpinned pair keeps its offset error (never converges to the
# leader frame), while its internal spacing is still held.
src4 = ("[pos, info] = formation([0 0; 1 0; 0 1; 1 1], "
        "[0 0; 1 0; 5 5; 6 5], "
        "'Adjacency', [0 1 0 0; 1 0 0 0; 0 0 0 1; 0 0 1 0]); ")
assert abs(num(src4 + "x = info.algebraicConnectivity;")) < 1e-9
assert num(src4 + "x = info.finalError;") > 1
assert abs(num(src4 + "x = pos(4,1) - pos(3,1);") - 1) < 1e-6
expect_error("formation([0 0; 1 0], [0 0]);")
expect_error("formation([0 0], [0 0], 'Gain', 0);")
expect_error("formation([0 0; 1 0], [0 0; 1 0], 'Adjacency', eye(3));")
print("phase 727 formation: all tests passed")
