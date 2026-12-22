#!/usr/bin/env python3
"""Phase 815 tests: frequencyresponse.

No-governor case has the closed form df(t) = -(loss/D)
(1 - exp(-D t / (2H))); pure inertia is a linear ramp at the
RoCoF; with a governor the steady state is f0 (1 - loss/(D+1/R))
and the nadir dips below it.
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


# H=5, D=1, no governor, loss 0.1: RoCoF -0.5 Hz/s, steady 45 Hz.
traj, info = run(
    "[traj, info] = frequencyresponse(0.1, [5 1 Inf 5 50], "
    "30, 0.01);", "traj")
assert abs(field(info, "rocofHzPerSec") + 0.5) < 1e-12
assert abs(field(info, "steadyStateHz") - 45) < 1e-12
# f(10 s) closed form.
idx = 1000
expected = 50 * (1 - 0.1 * (1 - math.exp(-1.0)))
assert abs(traj[idx, 0] - 10) < 1e-12
assert abs(traj[idx, 1] - expected) < 1e-9
assert abs(field(info, "finalHz") - 50 * (1 - 0.1
           * (1 - math.exp(-3.0)))) < 1e-9
# Pure inertia: linear ramp, no steady state.
traj, info = run(
    "[traj, info] = frequencyresponse(0.1, [5 0 Inf 5 50], "
    "4, 0.01);", "traj")
assert abs(field(info, "finalHz") - 48) < 1e-9
assert field(info, "steadyStateReached") == 0
assert abs(traj[200, 1] - 49) < 1e-9
# Governor droop 5%: steady state 50 (1 - 0.1/21), nadir below
# it but well above the no-governor floor, UFLS at 49.5 crossed
# on the way down (nadir is about 49.25 Hz).
traj, info = run(
    "[traj, info] = frequencyresponse(0.1, [5 1 0.05 5 50], "
    "60, 0.01, 49.5);", "traj")
steady = 50 * (1 - 0.1 / 21)
assert abs(field(info, "steadyStateHz") - steady) < 1e-12
assert field(info, "nadirHz") < steady
assert field(info, "nadirHz") > 48.5
assert abs(field(info, "finalHz") - steady) < 0.01
assert 0 < field(info, "uflsTime") < field(info, "nadirTime")
assert field(info, "settlingTime") < 60
# A small loss never reaches the UFLS threshold.
traj, info = run(
    "[traj, info] = frequencyresponse(0.01, [5 1 0.05 5 50], "
    "30, 0.01, 49);", "traj")
assert field(info, "uflsTime") == -1
assert field(info, "nadirHz") > 49.5
# Surplus generation: frequency rises symmetrically.
traj, info = run(
    "[traj, info] = frequencyresponse(-0.1, [5 1 Inf 5 50], "
    "30, 0.01);", "traj")
assert abs(field(info, "steadyStateHz") - 55) < 1e-12
assert field(info, "rocofHzPerSec") > 0
expect_error("[t, i] = frequencyresponse(0.1, [0 1 0.05 5]);")
expect_error("[t, i] = frequencyresponse(0.1, [5 1 -0.05 5]);")
expect_error("[t, i] = frequencyresponse(3, [5 1 0.05 5]);")
print("phase 815 frequencyresponse: all tests passed")
