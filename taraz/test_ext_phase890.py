#!/usr/bin/env python3
"""Phase 890 tests: actormodel.  Hand-traced mailbox rounds."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["states"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# One message hopping 1 -> 2 -> 3 inside a single round.
states, info = run("[states, info] = actormodel(3, {'1:10:2'});")
assert [float(v) for v in states[0]] == [10, 10, 10]
assert float(info["rounds"][0, 0]) == 1
assert float(info["processedCount"][0, 0]) == 3
assert float(info["forwardedCount"][0, 0]) == 2
assert row(info, "perActorProcessed") == [1, 1, 1]
# Hand trace, 2 actors, messages 1:'1:5:0' 2:'1:7:0' 3:'2:1:1':
# round1 A1 +5 (msg1), A2 +1 (msg3) forwards msg4 to A1 behind 7;
# round2 A1 +7 (msg2); round3 A1 +1 (msg4).  States 13 and 1.
states, info = run(
    "[states, info] = actormodel(2, "
    "{'1:5:0', '1:7:0', '2:1:1'});")
assert [float(v) for v in states[0]] == [13, 1]
assert row(info, "processedOrder") == [1, 3, 2, 4]
assert float(info["rounds"][0, 0]) == 3
assert row(info, "perActorProcessed") == [3, 1]
assert float(info["maxMailbox"][0, 0]) == 2
# Wrap-around forwarding from the last actor to the first.
states, info = run("[states, info] = actormodel(2, {'2:4:1'});")
assert [float(v) for v in states[0]] == [4, 4]
assert float(info["rounds"][0, 0]) == 2
# No hops: plain accumulation, one message per actor per round.
states, info = run(
    "[states, info] = actormodel(1, {'1:3:0', '1:4:0'});")
assert [float(v) for v in states[0]] == [7]
assert float(info["rounds"][0, 0]) == 2
expect_error("[states, info] = actormodel(2, {'3:1:0'});")
expect_error("[states, info] = actormodel(2, {'1:1:-1'});")
expect_error("[states, info] = actormodel(2, {'1:1'});")
expect_error("[states, info] = actormodel(0, {'1:1:0'});")
print("phase 890 actormodel: all tests passed")
