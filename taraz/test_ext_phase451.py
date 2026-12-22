#!/usr/bin/env python3
"""Phase 451 tests: epidemicsim. Deterministic degenerate cases."""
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

# beta = 0, gamma = 1: the 3 initial cases all recover in one step,
# nobody new is infected.
src = "[traj, info] = epidemicsim(10, 0, 1, 3, 2, 5); "
assert list(val(src + "x = traj(2,:);", "x").ravel()) == [1, 7, 0, 3]
assert num(src + "x = info.finalSize;") == 3
assert num(src + "x = info.attackRate;") == 0.3
assert num(src + "x = info.peakInfected;") == 3
assert num(src + "x = info.peakTime;") == 0
# Line network 1-2-3-4-5, beta = 1 per edge, gamma = 0: infection
# spreads exactly one hop per step from agent 1.
adj = ("[0 1 0 0 0; 1 0 1 0 0; 0 1 0 1 0; 0 0 1 0 1; 0 0 0 1 0]")
srcn = f"[traj, info] = epidemicsim(5, 1, 0, 1, 4, 5, {adj}); "
assert list(val(srcn + "x = traj(:,3);", "x").ravel()) == [1, 2, 3, 4, 5]
assert num(srcn + "x = info.finalSize;") == 5
assert num(srcn + "x = info.attackRate;") == 1
# Same network, beta = 0: no spread at all.
srcz = f"[traj, info] = epidemicsim(5, 0, 0, 1, 4, 5, {adj}); "
assert num(srcz + "x = info.finalI;") == 1
assert num(srcz + "x = info.finalS;") == 4
# Well-mixed epidemic: S+I+R conserved, attack rate grows with beta,
# seeded run reproducible, R0 = beta/gamma = 3.
srcw = "[traj, info] = epidemicsim(2000, 0.3, 0.1, 5, 80, 7); "
assert num(srcw + "x = traj(81,2) + traj(81,3) + traj(81,4);") == 2000
assert abs(num(srcw + "x = info.approxR0;") - 3) < 1e-12
assert num(srcw + "x = info.attackRate;") > 0.5   # R0=3 final size ~0.94
a = num(srcw + "x = info.peakInfected;")
b = num("[traj, info] = epidemicsim(2000, 0.3, 0.1, 5, 80, 7); "
        "x = info.peakInfected;")
assert a == b
# Subcritical R0 = 0.5: outbreak dies with a small final size.
srcs = "[traj, info] = epidemicsim(2000, 0.05, 0.1, 5, 80, 7); "
assert num(srcs + "x = info.attackRate;") < 0.05
expect_error("[traj, info] = epidemicsim(10, 0.3, 1.5, 1, 10);")
expect_error("[traj, info] = epidemicsim(10, 0.3, 0.1, 11, 10);")
expect_error("[traj, info] = epidemicsim(5, 2, 0, 1, 4, 5, eye(5));")
print("phase 451 epidemicsim: all tests passed")
