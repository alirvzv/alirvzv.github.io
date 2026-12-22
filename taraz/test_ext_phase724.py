#!/usr/bin/env python3
"""Phase 724 tests: gait. Hand-computed expected values."""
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


# Trot: diagonal pairs share phase (LF=RH, RF=LH), duty 1/2, so
# exactly two feet are down at almost every instant and there is no
# static stability margin.
src = "[t, fx, fz, info] = gait('trot', 'Duration', 1); "
assert num(src + "x = info.dutyFactor;") == 0.5
assert num(src + "x = info.phaseOffsets(1);") == \
    num(src + "x = info.phaseOffsets(4);")
assert num(src + "x = info.phaseOffsets(2);") == \
    num(src + "x = info.phaseOffsets(3);")
assert num(src + "x = max(sum(info.contact, 2));") <= 3
assert math.isnan(num(src + "x = info.minStabilityMargin;"))
# Speed by hand: stride 0.4, frequency 1, duty 0.5 -> 0.8 m/s.
assert abs(num(src + "x = info.speed;") - 0.8) < 1e-12
# Foot height peaks at StepHeight (default 0.1) and stance feet are
# on the ground.
assert abs(num(src + "x = max(max(fz));") - 0.1) < 2e-3
assert abs(num(src + "x = min(min(fz));")) < 1e-12
# Walk: duty 0.75, three feet down, positive static margin.
src2 = "[t, fx, fz, info] = gait('walk', 'Duration', 1); "
assert num(src2 + "x = info.dutyFactor;") == 0.75
# Ideal walk: origin rides the support-triangle edge at transitions
# (min margin 0) and sits well inside between them.
assert num(src2 + "x = info.minStabilityMargin;") > -1e-9
assert num(src2 + "x = info.meanStabilityMargin;") > 0.03
# Biped run has a flight phase: some instant with no foot down.
src3 = "[t, fx, fz, info] = gait('bipedrun', 'Duration', 1); "
assert num(src3 + "x = min(sum(info.contact, 2));") == 0
assert num(src3 + "x = info.legs;") == 2
# Stance sweep: LF of trot at t=0 touches down at +stride/2 = 0.2.
assert abs(num(src + "x = fx(1,1);") - 0.2) < 1e-12
expect_error("gait('crawl');")
expect_error("gait('trot', 'DutyFactor', 1);")
expect_error("gait('trot', 'StrideLength', 0);")
print("phase 724 gait: all tests passed")
