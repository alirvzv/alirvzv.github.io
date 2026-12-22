#!/usr/bin/env python3
"""Phase 900 tests: rwlockfair.  Hand-traced fair grants."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["starts"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Fairness: reader 0-5, writer arrives 1 and queues, reader
# arriving 2 must wait behind the writer: grants 0, 5, 7.
starts, info = run(
    "[starts, info] = rwlockfair([0 0 5; 1 1 2; 2 0 1]);")
assert [float(v) for v in starts[0]] == [0, 5, 7]
assert row(info, "finish") == [5, 7, 8]
assert row(info, "wait") == [0, 4, 5]
assert row(info, "grantOrder") == [1, 2, 3]
assert float(info["maxConcurrentReaders"][0, 0]) == 1
assert float(info["makespan"][0, 0]) == 8
assert float(info["maxWriterWait"][0, 0]) == 4
# Readers share: two readers at 0 run together, writer at 1
# waits for the longer reader (ends 3).
starts, info = run(
    "[starts, info] = rwlockfair([0 0 3; 0 0 2; 1 1 1]);")
assert [float(v) for v in starts[0]] == [0, 0, 3]
assert float(info["maxConcurrentReaders"][0, 0]) == 2
assert row(info, "finish") == [3, 2, 4]
# Writer first: readers batch-grant together when it finishes.
starts, info = run(
    "[starts, info] = rwlockfair([0 1 2; 0 0 1; 0 0 1]);")
assert [float(v) for v in starts[0]] == [0, 2, 2]
assert float(info["maxConcurrentReaders"][0, 0]) == 2
assert float(info["nReaders"][0, 0]) == 2
assert float(info["nWriters"][0, 0]) == 1
# Back-to-back writers serialize in arrival order.
starts, info = run(
    "[starts, info] = rwlockfair([0 1 2; 0 1 3; 10 0 1]);")
assert [float(v) for v in starts[0]] == [0, 2, 10]
assert float(info["meanWriterWait"][0, 0]) == 1
expect_error("[starts, info] = rwlockfair([0 2 1]);")
expect_error("[starts, info] = rwlockfair([0 0 0]);")
expect_error("[starts, info] = rwlockfair([1 0 1; 0 0 1]);")
expect_error("[starts, info] = rwlockfair([0 0]);")
print("phase 900 rwlockfair: all tests passed")
