#!/usr/bin/env python3
"""Phase 831 tests: sirsim.

Oracles: exponential decay when beta=0, conservation S+I+R=N,
the final-size equation ln(S0/Sinf)=R0*(1-Sinf/N), and the peak
condition S(peak) ~= N/R0.
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["traj"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# beta = 0: I decays as I0*exp(-gamma*t), S constant.
traj, info = run("[traj, info] = sirsim(1000, 0, 0.1, 50, 20);")
assert traj.shape == (21, 4)
assert abs(traj[10, 2] - 50 * math.exp(-1)) < 1e-6
assert abs(traj[20, 1] - 950) < 1e-9
assert abs(traj[20, 3] - 50 * (1 - math.exp(-2))) < 1e-6
assert field(info, "R0") == 0
assert field(info, "herdThreshold") == 0

# R0 = 3 epidemic: conservation, peak near S = N/R0, final size.
traj, info = run("[traj, info] = sirsim(10000, 0.3, 0.1, 10, 200);")
assert abs(field(info, "R0") - 3) < 1e-12
assert abs(field(info, "herdThreshold") - 2 / 3) < 1e-12
for row in traj:
    assert abs(row[1] + row[2] + row[3] - 10000) < 1e-6
peak_day = int(field(info, "peakDay"))
assert abs(traj[peak_day, 1] - 10000 / 3) < 400
assert field(info, "peakI") > 2500
s_inf = field(info, "finalS")
residual = math.log(9990 / s_inf) - 3 * (1 - s_inf / 10000)
assert abs(residual) < 0.01
assert 0.93 < field(info, "attackRate") < 0.95
# I is unimodal-ish: rises then falls to near zero.
assert traj[-1, 2] < 1
assert traj[5, 2] > traj[0, 2]

# Subcritical R0 < 1: I only declines, attack rate stays small.
traj, info = run("[traj, info] = sirsim(10000, 0.05, 0.1, 10, 100);")
assert field(info, "peakDay") == 0
assert field(info, "attackRate") < 0.01

expect_error("[traj, info] = sirsim(1000, 0.3, 0, 10, 30);")
expect_error("[traj, info] = sirsim(1000, 0.3, 0.1, 2000, 30);")
expect_error("[traj, info] = sirsim(1000, -0.3, 0.1, 10, 30);")
expect_error("[traj, info] = sirsim(1000, 0.3, 0.1, 10, 30, 0.3);")
expect_error("[traj, info] = sirsim(1000, 0.3, 0.1, 10);")
print("phase 831 sirsim: all tests passed")
