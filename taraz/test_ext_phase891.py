#!/usr/bin/env python3
"""Phase 891 tests: lockfreequeue.  Hand-traced Vyukov sequence
arithmetic on a capacity-4 ring."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["dequeued"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Fill 1..4, enq:5 fails (full), deq 1,2, enq:5 wraps into cell 0,
# then deq 3,4,5 and one deq fails (empty).
dequeued, info = run(
    "[dequeued, info] = lockfreequeue(4, {'enq:1', 'enq:2', "
    "'enq:3', 'enq:4', 'enq:5', 'deq', 'deq', 'enq:5', 'deq', "
    "'deq', 'deq', 'deq'});")
assert [float(v) for v in dequeued[0]] == [1, 2, 3, 4, 5]
assert float(info["failedEnq"][0, 0]) == 1
assert float(info["failedDeq"][0, 0]) == 1
assert float(info["enqueued"][0, 0]) == 5
assert float(info["size"][0, 0]) == 0
assert float(info["enqueuePos"][0, 0]) == 5
assert float(info["dequeuePos"][0, 0]) == 5
# Cell sequences by hand: cell0 last freed at dequeue pos 4 ->
# 4+4=8; cells 1,2,3 freed at positions 1,2,3 -> 5,6,7.
assert row(info, "cellSequences") == [8, 5, 6, 7]
# Partial contents stay in FIFO order.
dequeued, info = run(
    "[dequeued, info] = lockfreequeue(4, "
    "{'enq:10', 'enq:20', 'enq:30', 'deq'});")
assert [float(v) for v in dequeued[0]] == [10]
assert row(info, "finalContents") == [20, 30]
assert float(info["size"][0, 0]) == 2
# Dequeue from empty fails without touching positions.
dequeued, info = run("[dequeued, info] = lockfreequeue(2, {'deq'});")
assert dequeued.shape == (1, 0)
assert float(info["failedDeq"][0, 0]) == 1
assert float(info["dequeuePos"][0, 0]) == 0
# Capacity 2 wraps repeatedly.
dequeued, info = run(
    "[dequeued, info] = lockfreequeue(2, {'enq:1', 'enq:2', "
    "'deq', 'enq:3', 'deq', 'deq'});")
assert [float(v) for v in dequeued[0]] == [1, 2, 3]
expect_error("[dequeued, info] = lockfreequeue(3, {'deq'});")
expect_error("[dequeued, info] = lockfreequeue(4, {'push:1'});")
expect_error("[dequeued, info] = lockfreequeue(1, {'deq'});")
print("phase 891 lockfreequeue: all tests passed")
