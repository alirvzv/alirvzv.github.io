#!/usr/bin/env python3
"""Phase 832 tests: seirsim.

Oracles: closed form when beta=0 (E decays exponentially, I is
the convolution of E), conservation, and the latent period
delaying the peak relative to sirsim at equal R0 while the
final attack rate stays (nearly) the same.
"""
import math

from mr import run_source, EvalError


def run(src, var="traj"):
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


# beta = 0, sigma=0.2, gamma=0.1, E0=100, I0=10:
# E(t)=100 e^{-0.2t}; I(t)=10 e^{-0.1t} + A(e^{-0.2t}-e^{-0.1t}),
# A = sigma*E0/(gamma-sigma) = 20/(-0.1) = -200.
traj, info = run(
    "[traj, info] = seirsim(10000, 0, 0.2, 0.1, 100, 10, 30);")
assert traj.shape == (31, 5)
for t in (5, 10, 30):
    assert abs(traj[t, 2] - 100 * math.exp(-0.2 * t)) < 1e-5
    expect_i = 10 * math.exp(-0.1 * t) - 200 * (
        math.exp(-0.2 * t) - math.exp(-0.1 * t))
    assert abs(traj[t, 3] - expect_i) < 1e-5
assert abs(traj[30, 1] - 9890) < 1e-9
assert abs(field(info, "generationTime") - 15) < 1e-12

# Epidemic at R0 = 3: conservation and delayed peak vs SIR.
traj, info = run(
    "[traj, info] = seirsim(10000, 0.3, 0.2, 0.1, 20, 10, 250);")
assert abs(field(info, "R0") - 3) < 1e-12
for row in traj:
    assert abs(row[1] + row[2] + row[3] + row[4] - 10000) < 1e-6
sir_traj, sir_info = run(
    "[traj, info] = sirsim(10000, 0.3, 0.1, 10, 250);")
assert field(info, "peakDay") > field(sir_info, "peakDay") + 5
assert abs(field(info, "attackRate")
           - field(sir_info, "attackRate")) < 0.01
assert field(info, "peakE") > field(info, "peakI") * 0.5
assert traj[-1, 3] < 1 and traj[-1, 2] < 1

expect_error("[traj, info] = seirsim(1000, 0.3, 0, 0.1, 0, 10, 30);")
expect_error("[traj, info] = seirsim(1000, 0.3, 0.2, 0.1, 900, "
             "200, 30);")
expect_error("[traj, info] = seirsim(1000, 0.3, 0.2, -0.1, 0, 10, "
             "30);")
expect_error("[traj, info] = seirsim(1000, 0.3, 0.2, 0.1, 0, 10);")
print("phase 832 seirsim: all tests passed")
