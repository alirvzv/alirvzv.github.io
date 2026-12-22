#!/usr/bin/env python3
"""Phase 986 tests: perfregress.  Checksums against closed
forms; regression flags forced with huge/tiny baselines so
timing noise cannot flip the verdict."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bool(env["ok"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def cells(info, name):
    return [row[0] for row in info[name].data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


ok, info = run("[ok, info] = perfregress();")
assert ok
assert field(info, "nWorkloads") == 4
assert field(info, "repeats") == 3
assert field(info, "threshold") == 1.25
assert field(info, "checksOk") == 1
assert field(info, "nRegressed") == 0
assert math.isnan(field(info, "maxRatio"))
assert cells(info, "workloadNames") == [
    "matmul120", "fft8192", "sort20000", "script-vector"]
medians = [float(v) for v in info["medianSec"][0]]
assert all(0 < t < 60 for t in medians)
checks = [float(v) for v in info["checksums"][0]]
# Parseval ratio and the sum-of-squares closed form.
assert abs(checks[1] - 1.0) < 1e-9
assert abs(checks[3] - 100000 * 100001 * 200001 / 6) \
    <= 1e-6 * checks[3]
assert all(math.isfinite(c) for c in checks)
# Huge baseline: ratios far below 1, nothing regresses.
ok, info = run("[ok, info] = perfregress([1000 1000 1000 1000]);")
assert ok and field(info, "nRegressed") == 0
assert field(info, "maxRatio") < 0.01
assert [float(v) for v in info["regressed"][0]] == [0.0] * 4
ratios = [float(v) for v in info["ratio"][0]]
medians = [float(v) for v in info["medianSec"][0]]
for ratio, median in zip(ratios, medians):
    assert abs(ratio - median / 1000) < 1e-15
# Tiny baseline: every workload regresses past 1.25.
ok, info = run(
    "[ok, info] = perfregress([1e-9 1e-9 1e-9 1e-9], 1.25);")
assert not ok and field(info, "nRegressed") == 4
assert [float(v) for v in info["regressed"][0]] == [1.0] * 4
assert field(info, "maxRatio") > 1e6
# Empty baseline behaves like no baseline.
ok, info = run("[ok, info] = perfregress([], 2);")
assert ok and field(info, "threshold") == 2
expect_error("[ok, info] = perfregress([1 2 3]);")
expect_error("[ok, info] = perfregress([1 1 1 -1]);")
expect_error("[ok, info] = perfregress([], 0.5);")
expect_error("[ok, info] = perfregress([], 1, 2);")
print("phase 986 perfregress: all tests passed")
