#!/usr/bin/env python3
"""Phase 889 tests: cspchannel.  Hand-traced blocking sends and
receives at capacities 1 and 0."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["received"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Capacity 1: send:2 blocks until the first recv frees the slot.
received, info = run(
    "[received, info] = cspchannel(1, "
    "{'send:1', 'send:2', 'recv', 'recv'});")
assert [float(v) for v in received[0]] == [1, 2]
assert float(info["completedSends"][0, 0]) == 2
assert float(info["blockedSenders"][0, 0]) == 0
assert float(info["maxOccupancy"][0, 0]) == 1
assert float(info["deadlock"][0, 0]) == 0
# Capacity 0 rendezvous, sender first then receiver first.
received, info = run(
    "[received, info] = cspchannel(0, {'send:7', 'recv'});")
assert [float(v) for v in received[0]] == [7]
received, info = run(
    "[received, info] = cspchannel(0, {'recv', 'send:9'});")
assert [float(v) for v in received[0]] == [9]
assert float(info["blockedReceivers"][0, 0]) == 0
# FIFO wake-up: two blocked senders enter in order.
received, info = run(
    "[received, info] = cspchannel(1, "
    "{'send:1', 'send:2', 'send:3', 'recv', 'recv', 'recv'});")
assert [float(v) for v in received[0]] == [1, 2, 3]
# Script ends with a blocked sender: deadlock, buffer keeps 1.
received, info = run(
    "[received, info] = cspchannel(1, {'send:1', 'send:2'});")
assert received.shape == (1, 0)
assert float(info["blockedSenders"][0, 0]) == 1
assert float(info["deadlock"][0, 0]) == 1
assert row(info, "buffered") == [1]
assert row(info, "pendingSendValues") == [2]
assert float(info["completedSends"][0, 0]) == 1
# Blocked receivers at the end.
received, info = run(
    "[received, info] = cspchannel(2, {'recv', 'recv'});")
assert float(info["blockedReceivers"][0, 0]) == 2
assert float(info["deadlock"][0, 0]) == 1
expect_error("[received, info] = cspchannel(-1, {'recv'});")
expect_error("[received, info] = cspchannel(1, {'send'});")
expect_error("[received, info] = cspchannel(1, {'peek'});")
print("phase 889 cspchannel: all tests passed")
