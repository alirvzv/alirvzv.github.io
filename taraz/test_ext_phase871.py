#!/usr/bin/env python3
"""Phase 871 tests: benchPrecise.  Timing itself is not asserted
to a value (that would be flaky); the contract is: positive
median, repeats within [MinRepeats, MaxRepeats], CI bracketing
the median, inner calibration engaged for a trivial handle."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["t"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


t, info = run("[t, info] = benchPrecise(@() sum(1:100), "
              "'MinRepeats', 5, 'MaxRepeats', 40, 'Warmup', 2);")
assert float(t[0, 0]) > 0
assert field(info, "median") == float(t[0, 0])
assert 5 <= field(info, "repeats") <= 40
assert field(info, "ciLow") <= field(info, "median") \
    <= field(info, "ciHigh")
assert field(info, "minTime") <= field(info, "median") \
    <= field(info, "maxTime")
assert field(info, "inner") >= 1
assert field(info, "warmup") == 2
assert field(info, "targetRelErr") == 0.05
assert info["times"].shape[1] == int(field(info, "repeats"))
# A trivial handle forces inner-loop calibration above 1.
t, info = run("[t, info] = benchPrecise(@() sqrt(2), "
              "'MinRepeats', 5, 'MaxRepeats', 20);")
assert float(t[0, 0]) > 0
assert field(info, "inner") > 1
# Loose target converges at MinRepeats.
t, info = run("[t, info] = benchPrecise(@() sum(1:1000), "
              "'TargetRelErr', 0.9, 'MinRepeats', 5, "
              "'MaxRepeats', 50);")
assert field(info, "converged") == 1
assert field(info, "repeats") == 5
assert field(info, "relErr") <= 0.9
expect_error("[t, info] = benchPrecise(3);")
expect_error("[t, info] = benchPrecise(@() 1, "
             "'TargetRelErr', 2);")
expect_error("[t, info] = benchPrecise(@() 1, "
             "'MinRepeats', 50, 'MaxRepeats', 10);")
print("phase 871 benchPrecise: all tests passed")
