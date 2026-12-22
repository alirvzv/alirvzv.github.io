#!/usr/bin/env python3
"""Phase 987 tests: memregress.  Theoretical bytes exact by
hand; regression flags forced with huge/tiny baselines."""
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


ok, info = run("[ok, info] = memregress();")
assert ok
assert field(info, "nAllocations") == 4
assert field(info, "threshold") == 1.25
assert field(info, "peaksCover") == 1
assert field(info, "nRegressed") == 0
assert math.isnan(field(info, "maxRatio"))
assert cells(info, "allocNames") == [
    "zeros200x200", "ones100x1000", "zeros50x50x20",
    "gram100x100"]
theory = [float(v) for v in info["theoryBytes"][0]]
# numel * 8 by hand.
assert theory == [200 * 200 * 8, 100 * 1000 * 8,
                  50 * 50 * 20 * 8, 100 * 100 * 8]
assert field(info, "totalTheoryBytes") == sum(theory)
peaks = [float(v) for v in info["peakBytes"][0]]
assert all(p >= 0.9 * t for p, t in zip(peaks, theory))
peak_ratio = [float(v) for v in info["peakRatio"][0]]
for ratio, peak, t in zip(peak_ratio, peaks, theory):
    assert abs(ratio - peak / t) < 1e-12
# Baseline equal to theory: ratios exactly 1, no regression.
ok, info = run(
    "[ok, info] = memregress([320000 800000 400000 80000]);")
assert ok and field(info, "nRegressed") == 0
assert [float(v) for v in info["ratio"][0]] == [1.0] * 4
assert field(info, "maxRatio") == 1
# Baseline at half of theory: ratios 2 > 1.25, all regress;
# with threshold 3 the same baseline passes.
ok, info = run(
    "[ok, info] = memregress([160000 400000 200000 40000]);")
assert not ok and field(info, "nRegressed") == 4
assert [float(v) for v in info["ratio"][0]] == [2.0] * 4
ok, info = run(
    "[ok, info] = memregress([160000 400000 200000 40000], 3);")
assert ok and field(info, "nRegressed") == 0
expect_error("[ok, info] = memregress([1 2]);")
expect_error("[ok, info] = memregress([1 1 1 0]);")
expect_error("[ok, info] = memregress([], 0.5);")
expect_error("[ok, info] = memregress([], 1, 2);")
print("phase 987 memregress: all tests passed")
