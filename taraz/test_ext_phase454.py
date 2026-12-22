#!/usr/bin/env python3
"""Phase 454 tests: maintsim. Deterministic lifetime hand cases."""
import math

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Lifetime exactly 30, no PM, repair 5, horizon 100:
# failures at 30 and 65 (next would be 100, the horizon, uncounted),
# downtime 10, availability 0.9, MTBF observed 90/2 = 45.
src = ("[per, info] = maintsim(100, 0, 30, Inf, 2, 5); "
       "x = [info.failures info.pmCount info.downtime "
       "info.availability info.mtbfObserved];")
r = run_source(src)
assert list(r.env["per"].ravel()) == [2, 0, 10, 0.9]
assert list(r.env["x"].ravel()) == [2, 0, 10, 0.9, 45]
# PM every 20 (duration 2) beats the 30 lifetime: PMs at 20, 42, 64,
# 86; no failures; downtime 8; availability 0.92.
src2 = ("[per, info] = maintsim(100, 0, 30, 20, 2, 5, 1, 1, "
        "[10 100 3]); x = [info.failures info.pmCount info.downtime "
        "info.availability info.totalCost];")
r2 = run_source(src2)
assert list(r2.env["x"].ravel()) == [0, 4, 8, 0.92, 64]  # 4*10+8*3
assert math.isinf(float(r2.env["x"][0, 0])) is False
# Two identical deterministic machines double the counts.
src3 = ("[per, info] = maintsim(100, 0, 30, Inf, 2, 5, 1, 2); "
        "x = [info.failures info.downtime info.availability];")
r3 = run_source(src3)
assert list(r3.env["x"].ravel()) == [4, 20, 0.9]
assert r3.env["per"].shape == (2, 4)
# Weibull failures: seeded reproducibility and sane availability.
s4 = ("[per, info] = maintsim(1000, 2, 100, Inf, 2, 10, 7, 5); "
      "x = [info.failures info.availability];")
a = run_source(s4).env["x"].ravel()
b = run_source(s4).env["x"].ravel()
assert list(a) == list(b)
assert a[0] > 0 and 0 < a[1] < 1
expect_error("[per, info] = maintsim(100, 0, 30, 0, 2, 5);")
expect_error("[per, info] = maintsim(-100, 0, 30, 20, 2, 5);")
expect_error("[per, info] = maintsim(100, 0, -30, 20, 2, 5);")
print("phase 454 maintsim: all tests passed")
