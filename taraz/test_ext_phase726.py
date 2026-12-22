#!/usr/bin/env python3
"""Phase 726 tests: swarm. Hand-computed expected values."""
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


# Out of perception range, no goal: exact straight lines.
# Boid 1: (0,0) + 5*(1,0) = (5,0); boid 2: (100,0) + 5*(0,2).
src = ("[pos, vel, info] = swarm([0 0; 100 0], [1 0; 0 2], "
       "'Duration', 5); ")
assert abs(num(src + "x = pos(1,1);") - 5) < 1e-9
assert abs(num(src + "x = pos(2,2);") - 10) < 1e-9
# Identical velocities: polarisation exactly 1.
src2 = ("[pos, vel, info] = swarm([0 0; 10 0; 0 10], "
        "[1 0; 1 0; 1 0], 'Duration', 1); ")
assert abs(num(src2 + "x = info.polarisation;") - 1) < 1e-9
# Alignment only, two boids in range: mean velocity is preserved
# (symmetric updates) and the velocity difference shrinks.
src3 = ("[pos, vel, info] = swarm([0 0; 1 0], [2 0; 0 0], "
        "'Weights', [0 1 0], 'Duration', 2, 'MaxSpeed', 10); ")
assert abs(num(src3 + "x = mean(vel(:,1));") - 1) < 1e-9
assert abs(num(src3 + "x = vel(1,1) - vel(2,1);")) < 0.5
# Cohesion only pulls the pair together: spread shrinks.
src4 = ("[pos, vel, info] = swarm([0 0; 1.5 0], [0 0; 0 0], "
        "'Weights', [0 0 0.5], 'Duration', 3); ")
assert num(src4 + "x = info.spread;") < 0.75
# Separation pushes a close pair apart.
src5 = ("[pos, vel, info] = swarm([0 0; 0.2 0], [0 0; 0 0], "
        "'Weights', [1 0 0], 'Duration', 1); ")
assert num(src5 + "x = info.meanNearestNeighbour;") > 0.2
# Goal attraction moves the centroid toward the goal.
src6 = ("[pos, vel, info] = swarm([0 0; 0 1], [0 0; 0 0], "
        "'Goal', [10 0], 'Duration', 5); ")
assert num(src6 + "x = info.centroid(1);") > 1
expect_error("swarm([0 0], [1 0; 0 1]);")
expect_error("swarm([0 0], [1 0], 'Weights', [1 1]);")
expect_error("swarm([0 0], [1 0], 'MaxSpeed', 0);")
print("phase 726 swarm: all tests passed")
