#!/usr/bin/env python3
"""Phase 812 tests: gaussplume.

Ground-level centreline concentration for class D rural is
recomputed here from the Briggs sigmas and the Gaussian formula
with ground reflection; symmetry, stability ordering, urban
sigmas and plume rise are checked directionally.
"""
import math

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


c, info = run(
    "[C, info] = gaussplume(10, 5, 50, 'D', [1000 0 0]);", "C")
sy = 0.08 * 1000 / math.sqrt(1 + 0.0001 * 1000)
sz = 0.06 * 1000 / math.sqrt(1 + 0.0015 * 1000)
expected = (10 / (2 * math.pi * 5 * sy * sz)
            * 2 * math.exp(-50 ** 2 / (2 * sz ** 2))) * 1e6
assert abs(c[0, 0] - expected) / expected < 1e-12
assert abs(info["sigmaY"][0, 0] - sy) < 1e-12
assert abs(info["sigmaZ"][0, 0] - sz) < 1e-12
assert field(info, "effectiveHeight") == 50
# Numeric class equals the letter; crosswind symmetry.
c2, _ = run("[C, info] = gaussplume(10, 5, 50, 4, [1000 0 0]);",
            "C")
assert abs(c2[0, 0] - c[0, 0]) < 1e-12
c3, _ = run(
    "[C, info] = gaussplume(10, 5, 50, 'D', "
    "[1000 100 0; 1000 -100 0; 1000 0 0]);", "C")
assert abs(c3[0, 0] - c3[1, 0]) < 1e-12
assert c3[0, 0] < c3[2, 0]
# Unstable class A disperses more: lower ground concentration
# far downwind than stable class F at the same point?  At 5 km
# the F plume is still narrow and aloft, so compare sigmas.
_, info_a = run("[C, info] = gaussplume(10, 5, 50, 'A', "
                "[1000 0 0]);", "C")
_, info_f = run("[C, info] = gaussplume(10, 5, 50, 'F', "
                "[1000 0 0]);", "C")
assert info_a["sigmaZ"][0, 0] > info_f["sigmaZ"][0, 0]
assert info_a["sigmaY"][0, 0] > info_f["sigmaY"][0, 0]
# Urban sigmas exceed rural for class D.
_, info_u = run(
    "[C, info] = gaussplume(10, 5, 50, 'D', [1000 0 0], "
    "[1 10 400 300], 1);", "C")
assert info_u["sigmaY"][0, 0] > sy
# Hot stack: Briggs rise lifts the plume and lowers the
# ground-level centreline concentration nearby.
flux = 9.81 * 15 * 2 ** 2 * (450 - 300) / (4 * 450)
rise = 21.425 * flux ** 0.75 / 5 if flux < 55 \
    else 38.71 * flux ** 0.6 / 5
c_hot, info_hot = run(
    "[C, info] = gaussplume(10, 5, 50, 'D', [500 0 0], "
    "[2 15 450 300]);", "C")
assert abs(field(info_hot, "plumeRise") - rise) < 1e-9
assert abs(field(info_hot, "effectiveHeight") - (50 + rise)) < 1e-9
c_cold, _ = run("[C, info] = gaussplume(10, 5, 50, 'D', "
                "[500 0 0]);", "C")
assert c_hot[0, 0] < c_cold[0, 0]
expect_error("[C, i] = gaussplume(10, 0, 50, 'D', [1000 0 0]);")
expect_error("[C, i] = gaussplume(10, 5, 50, 'G', [1000 0 0]);")
expect_error("[C, i] = gaussplume(10, 5, 50, 'D', [-100 0 0]);")
print("phase 812 gaussplume: all tests passed")
