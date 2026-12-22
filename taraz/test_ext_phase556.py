#!/usr/bin/env python3
"""Phase 556 tests: posture. Hand-computed expected values."""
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

# Neutral posture: every REBA segment 1, Table A/B/C give 1,
# action level 0; RULA segments all 1.
src = "[reba, info] = posture(0, 0, 0, 80, 0, 0); "
assert num(src + "x = reba;") == 1
assert num(src + "x = info.actionLevel;") == 0
seg = val(src + "x = info.rulaSegments;", "x")
assert [float(v) for v in seg[0]] == [1, 1, 1, 1, 1, 1]
# Worst case: trunk 70+twist=5, neck 30+twist=3, legs unilateral
# + knee 70 = 4, upper 100+raised+abducted = 6, lower 30 -> 2,
# wrist 30+deviation = 3, load 15 kg + shock = 3, coupling 3,
# activity 3: scoreA = 9+3 = 12, scoreB = 9+3 = 12,
# REBA = min(15, 12+3) = 15, action 4.
src2 = ("[reba, info] = posture(70, 30, 100, 30, 30, 15, "
        "[1 1 1 70 1 1 0 1 1 3 3]); ")
assert num(src2 + "x = info.trunkScore;") == 5
assert num(src2 + "x = info.scoreA;") == 12
assert num(src2 + "x = info.scoreB;") == 12
assert num(src2 + "x = reba;") == 15
assert num(src2 + "x = info.actionLevel;") == 4
# Monotonicity: deeper trunk flexion never lowers REBA.
r1 = num("[r, i] = posture(10, 0, 0, 80, 0, 0); x = r;")
r2 = num("[r, i] = posture(70, 0, 0, 80, 0, 0); x = r;")
assert r2 >= r1
expect_error("[r, i] = posture(0, 0, 0, 80, 0, -1);")
expect_error("[r, i] = posture(0, 0, 0, 80, 0, 0, [1 1 1]);")
print("phase 556 posture: all tests passed")
