#!/usr/bin/env python3
"""Phase 887 tests: processpoolmap.  Hand-computed cubes and
chunk sizes; pickle byte count bounded below by the raw payload."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["y"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Cubes of 1..4 on two worker processes.
y, info = run("[y, info] = processpoolmap([1 2 3 4], 2, 'cube');")
assert [float(v) for v in y[0]] == [1, 8, 27, 64]
assert row(info, "chunkSizes") == [2, 2]
assert row(info, "workerOf") == [1, 1, 2, 2]
assert float(info["usedProcesses"][0, 0]) == 1
# Pickled chunks carry at least the 8 bytes per double payload.
assert float(info["bytesSent"][0, 0]) >= 8 * 4
# Seven elements, three workers: sizes 3, 2, 2; squares by hand.
y, info = run("[y, info] = processpoolmap(1:7, 3);")
assert [float(v) for v in y[0]] == [1, 4, 9, 16, 25, 36, 49]
assert row(info, "chunkSizes") == [3, 2, 2]
assert row(info, "workerOf") == [1, 1, 1, 2, 2, 3, 3]
# Single worker still goes through a process.
y, info = run("[y, info] = processpoolmap([9 16], 1, 'sqrt');")
assert [float(v) for v in y[0]] == [3, 4]
assert float(info["chunksUsed"][0, 0]) == 1
expect_error("[y, info] = processpoolmap([1 2], 9);")
expect_error("[y, info] = processpoolmap([-4], 1, 'sqrt');")
expect_error("[y, info] = processpoolmap([1 2], 2, 'bogus');")
print("phase 887 processpoolmap: all tests passed")
