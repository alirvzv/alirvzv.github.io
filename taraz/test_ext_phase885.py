#!/usr/bin/env python3
"""Phase 885 tests: bottleneck.  [50 30 20]: critical share
1/2, Amdahl speedup if removed 2, if halved 1/(3/4)=4/3."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["idx"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


idx, info = run("[idx, info] = bottleneck([50 30 20]);")
assert idx == 1
assert field(info, "criticalShare") == 0.5
assert field(info, "criticalPercent") == 50
assert field(info, "speedupIfRemoved") == 2
assert abs(field(info, "speedupIfHalved") - 4 / 3) < 1e-12
assert field(info, "total") == 100
assert [float(v) for v in info["shares"][0]] == [0.5, 0.3, 0.2]
assert [float(v) for v in info["order"][0]] == [1, 2, 3]
# Unsorted with names: cpu dominates.
idx, info = run("[idx, info] = bottleneck([10 70 20], "
                "{'io', 'cpu', 'net'});")
assert idx == 2
assert info["criticalName"] == "cpu"
assert [float(v) for v in info["order"][0]] == [2, 3, 1]
cum = [float(v) for v in info["cumulativeShares"][0]]
assert abs(cum[0] - 0.7) < 1e-12
assert abs(cum[1] - 0.9) < 1e-12
assert abs(cum[2] - 1.0) < 1e-12
# A 10% stage caps the gain at 1/0.9 even if eliminated.
idx, info = run("[idx, info] = bottleneck([90 10]);")
assert idx == 1
assert abs(field(info, "speedupIfRemoved") - 10) < 1e-12
# Single stage: removal speedup is infinite.
idx, info = run("[idx, info] = bottleneck([5]);")
assert idx == 1
assert math.isinf(field(info, "speedupIfRemoved"))
assert field(info, "speedupIfHalved") == 2
expect_error("[idx, info] = bottleneck([50 0 20]);")
expect_error("[idx, info] = bottleneck([50 -1]);")
expect_error("[idx, info] = bottleneck([50 30], {'only'});")
print("phase 885 bottleneck: all tests passed")
