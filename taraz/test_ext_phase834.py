#!/usr/bin/env python3
"""Phase 834 tests: nowcast.  Hand-computed completeness."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["corrected"][0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# delay [0.5 0.5]: completeness [1 1 0.5], so [100 100 50]
# corrects to [100 100 100]; SE last = sqrt(50*0.5)/0.5 = 10.
corr, info = run("[corrected, info] = nowcast([100 100 50], "
                 "[0.5 0.5]);")
assert list(corr) == [100.0, 100.0, 100.0]
assert list(info["completeness"][0]) == [1.0, 1.0, 0.5]
assert abs(info["standardError"][0][2] - 10) < 1e-12
assert field(info, "totalObserved") == 250
assert field(info, "totalCorrected") == 300
assert abs(field(info, "meanDelay") - 0.5) < 1e-12

# delay [0.2 0.4 0.25 0.15]: CDF [0.2 0.6 0.85 1]; observed
# [80 95 110 90 60 35] -> completeness [1 1 1 0.85 0.6 0.2].
corr, info = run("[corrected, info] = nowcast([80 95 110 90 60 "
                 "35], [0.2 0.4 0.25 0.15]);")
expect = [80, 95, 110, 90 / 0.85, 100, 175]
for got, want in zip(corr, expect):
    assert abs(got - want) < 1e-9
assert abs(field(info, "lastCompleteness") - 0.2) < 1e-12
assert abs(field(info, "meanDelay")
           - (0.4 + 0.5 + 0.45)) < 1e-12

# No delay at all: identity.
corr, info = run("[corrected, info] = nowcast([3 7 9], [1]);")
assert list(corr) == [3.0, 7.0, 9.0]
assert field(info, "meanDelay") == 0

# Unnormalised delay weights normalise the same way.
corr2, _ = run("[corrected, info] = nowcast([100 100 50], [2 2]);")
assert list(corr2) == [100.0, 100.0, 100.0]

expect_error("[corrected, info] = nowcast([10 5], [0 1]);")
expect_error("[corrected, info] = nowcast([10 -5], [0.5 0.5]);")
expect_error("[corrected, info] = nowcast([10 5], [0 0]);")
expect_error("[corrected, info] = nowcast([10 5]);")
print("phase 834 nowcast: all tests passed")
