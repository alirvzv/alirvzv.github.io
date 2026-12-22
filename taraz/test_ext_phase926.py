#!/usr/bin/env python3
"""Phase 926 tests: gengc.  Minor/promotion/overflow/major and
out-of-memory scenarios simulated by hand in the comments."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["minor"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Eden 30 holds three 10s; the 4th allocation runs one minor
# GC: three live survivors age to 1 (< tenure 2) into survivor
# space, 4th lands in eden.  Young = 30 + 10 = 40.
minor, info = run("[minor, info] = gengc([10 10 10 10], "
                  "[4 4 4 4], [30 100 1000 2]);")
assert minor == 1
assert field(info, "promotedBytes") == 0
assert field(info, "survivorBytes") == 30
assert field(info, "edenBytes") == 10
assert field(info, "youngBytes") == 40
assert field(info, "oldBytes") == 0
assert field(info, "majorGC") == 0
# Tenure 1: the same minor GC promotes all three.
minor, info = run("[minor, info] = gengc([10 10 10 10], "
                  "[4 4 4 4], [30 100 1000 1]);")
assert minor == 1
assert field(info, "promotedBytes") == 30
assert field(info, "oldBytes") == 30
assert field(info, "youngBytes") == 10
# First object dead by the minor GC: reclaimed, two survive.
minor, info = run("[minor, info] = gengc([10 10 10 10], "
                  "[1 4 4 4], [30 100 1000 2]);")
assert field(info, "reclaimedBytes") == 10
assert field(info, "survivorBytes") == 20
assert field(info, "youngBytes") == 30
# Survivor overflow: capacity 15 fits one 10; the other two
# promote despite tenure 5.
minor, info = run("[minor, info] = gengc([10 10 10 10], "
                  "[4 4 4 4], [30 15 1000 5]);")
assert field(info, "promotedBytes") == 20
assert field(info, "survivorBytes") == 10
assert field(info, "oldBytes") == 20
# Major GC: eden 10, tenure 1, old 15.  Step2 minor promotes
# obj1 (old 10); step3 minor promotes obj2 (old 20 > 15) so a
# major GC reclaims obj1 (death 2 < 3): old back to 10.
minor, info = run("[minor, info] = gengc([10 10 10], "
                  "[2 3 3], [10 100 15 1]);")
assert minor == 2
assert field(info, "majorGC") == 1
assert field(info, "reclaimedBytes") == 10
assert field(info, "oldBytes") == 10
assert field(info, "youngBytes") == 10
# Large object goes straight to old.
minor, info = run("[minor, info] = gengc([50 10], [2 2], "
                  "[30 100 1000 2]);")
assert minor == 0
assert field(info, "directOldBytes") == 50
assert field(info, "oldBytes") == 50
assert field(info, "youngBytes") == 10
# Out of memory: old 25, everything live and promoted.
expect_error("[minor, info] = gengc([10 10 10 10], "
             "[4 4 4 4], [10 100 25 1]);")
expect_error("[minor, info] = gengc([10 10], [2], [30 100 1000 2]);")
expect_error("[minor, info] = gengc([10 10], [0 2], [30 100 1000 2]);")
expect_error("[minor, info] = gengc([10], [1], [30 100 1000]);")
print("phase 926 gengc: all tests passed")
