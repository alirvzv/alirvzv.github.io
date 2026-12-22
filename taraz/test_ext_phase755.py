#!/usr/bin/env python3
"""Phase 755 tests: paxos. Chosen value derived by hand."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Basic: the single proposer's value is chosen by all acceptors.
src = "out = paxos(5, {'A'}, 'basic'); "
assert val(src + "x = out.chosen;") == "A"
assert list(val(src + "x = out.acceptCounts;")[0]) == [5]
assert val(src + "x = out.majority;")[0, 0] == 3
# Duel: proposer 2's higher ballot wins, so B is chosen; proposer 1
# retries at ballot 3 and is forced to re-propose B, so every
# acceptor ends holding B and A is accepted nowhere.
src2 = "out = paxos(5, {'A','B'}, 'duel'); "
assert val(src2 + "x = out.chosen;") == "B"
assert val(src2 + "x = out.chosenBallotRound;")[0, 0] == 2
assert val(src2 + "x = out.chosenBallotProposer;")[0, 0] == 2
assert list(val(src2 + "x = out.acceptCounts;")[0]) == [0, 5]
assert list(val(src2 + "x = out.promisedRounds;")[0]) == [3] * 5
trace = run_source(src2).env["out"].data[0][0]["trace"].data[0]
assert any("forced to re-propose B" in t for t in trace)
assert any("chosen B" in t for t in trace)
# Crash: 2 of 5 down, remaining majority of 3 still chooses.
src3 = "out = paxos(5, {'A'}, 'crash'); "
assert val(src3 + "x = out.chosen;") == "A"
assert list(val(src3 + "x = out.alive;")[0]) == \
    [False, False, True, True, True]
assert list(val(src3 + "x = out.acceptCounts;")[0]) == [3]
# Even acceptor counts work; majority is floor(n/2)+1.
src4 = "out = paxos(4, {'A','B'}, 'duel'); "
assert val(src4 + "x = out.chosen;") == "B"
assert val(src4 + "x = out.majority;")[0, 0] == 3
expect_error("out = paxos(5, {'A'}, 'duel');")
expect_error("out = paxos(2, {'A'}, 'crash');")
expect_error("out = paxos(0, {'A'}, 'basic');")
print("phase 755 paxos: all tests passed")
