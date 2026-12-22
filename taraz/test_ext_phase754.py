#!/usr/bin/env python3
"""Phase 754 tests: raft. Safety properties across seeds/scenarios."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Basic: one leader in term 1, all entries committed, logs identical.
src = "out = raft(5, 6, 1, 'basic'); "
assert list(val(src + "x = out.committedValues;")[0]) == \
    [1, 2, 3, 4, 5, 6]
assert val(src + "x = out.term;")[0, 0] == 1
assert list(val(src + "x = out.logLengths;")[0]) == [7] * 5
assert val(src + "x = out.majority;")[0, 0] == 3
# Leader-crash: new leader in term 2, log still completed, exactly
# one node down and it is the crashed first leader.
src2 = "out = raft(5, 6, 1, 'leader-crash'); "
assert list(val(src2 + "x = out.committedValues;")[0]) == \
    [1, 2, 3, 4, 5, 6]
assert val(src2 + "x = out.term;")[0, 0] == 2
leaders = list(val(src2 + "x = out.leadersPerTerm;")[0])
assert len(leaders) == 2 and leaders[0] != leaders[1]
assert val(src2 + "x = out.crashedLeader;")[0, 0] == leaders[0]
alive = list(val(src2 + "x = out.alive;")[0])
assert alive.count(False) == 1
assert alive[int(leaders[0]) - 1] is False or \
    alive[int(leaders[0]) - 1] == False  # noqa: E712
# Partition: majority commits everything; the minority leader's
# uncommitted entry (1000) is overwritten after healing, so no log
# contains it and all logs agree.
for seed in (1, 2, 3, 7, 11):
    s = f"out = raft(5, 6, {seed}, 'partition'); "
    assert list(val(s + "x = out.committedValues;")[0]) == \
        [1, 2, 3, 4, 5, 6], seed
    logs = val(s + "x = out.logValues;")
    assert 1000 not in logs, seed
    assert all(list(logs[i]) == list(logs[0]) for i in range(5)), seed
# Sweep: every scenario commits exactly the client entries.
for scenario in ("basic", "leader-crash", "partition"):
    for seed in range(1, 9):
        s = f"out = raft(3, 5, {seed}, '{scenario}'); "
        assert list(val(s + "x = out.committedValues;")[0]) == \
            [1, 2, 3, 4, 5], (scenario, seed)
expect_error("out = raft(4, 5, 1, 'basic');")
expect_error("out = raft(1, 5, 1, 'partition');")
expect_error("out = raft(5, 5, 1, 'byzantine');")
print("phase 754 raft: all tests passed")
