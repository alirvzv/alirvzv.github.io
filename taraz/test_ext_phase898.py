#!/usr/bin/env python3
"""Phase 898 tests: circuitbreaker.  Hand-traced state machine."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["results"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Threshold 2, timeout 5: failures at 0,1 open until 6; calls at
# 2,3 rejected; half-open success at 10 closes; failure at 11
# counts 1 and stays closed.
results, info = run(
    "[results, info] = circuitbreaker([0 1 2 3 10 11], "
    "[0 0 1 1 1 0], 2, 5);")
assert [float(v) for v in results[0]] == [2, 2, 0, 0, 1, 2]
assert row(info, "stateAfter") == [0, 1, 1, 1, 0, 0]
assert float(info["rejected"][0, 0]) == 2
assert float(info["openCount"][0, 0]) == 1
assert float(info["finalState"][0, 0]) == 0
assert float(info["consecutiveFailures"][0, 0]) == 1
transitions = [[float(v) for v in r] for r in info["transitions"]]
assert transitions == [[1, 0, 1], [10, 1, 2], [10, 2, 0]]
# Half-open failure reopens: threshold 1, timeout 5; fail at 0
# opens until 5, trial at 10 fails and reopens until 15, call at
# 12 rejected, trial at 20 succeeds.
results, info = run(
    "[results, info] = circuitbreaker([0 10 12 20], "
    "[0 0 1 1], 1, 5);")
assert [float(v) for v in results[0]] == [2, 2, 0, 1]
assert float(info["openCount"][0, 0]) == 2
assert float(info["rejected"][0, 0]) == 1
# A success resets the consecutive-failure count.
results, info = run(
    "[results, info] = circuitbreaker([0 1 2 3], [0 1 0 0], 2, 5);")
assert [float(v) for v in results[0]] == [2, 1, 2, 2]
assert row(info, "stateAfter") == [0, 0, 0, 1]
# Trial exactly at open_until is allowed (not rejected).
results, info = run(
    "[results, info] = circuitbreaker([0 5], [0 1], 1, 5);")
assert [float(v) for v in results[0]] == [2, 1]
expect_error(
    "[results, info] = circuitbreaker([0 1], [0 2], 2, 5);")
expect_error(
    "[results, info] = circuitbreaker([1 0], [0 1], 2, 5);")
expect_error(
    "[results, info] = circuitbreaker([0 1], [0 1], 0, 5);")
print("phase 898 circuitbreaker: all tests passed")
