#!/usr/bin/env python3
"""Phase 173 tests: timer lifecycle (hand-computed)."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


base = ("t = timer('TimerFcn', @(t, e) t.Period * 10,"
        " 'Period', 2, 'Name', 'job');")
# fresh timer: off, zero tasks
assert val(base + "r = t.Running;", "r") == "off"
assert val(base + "n = t.TasksExecuted;", "n")[0, 0] == 0
# start + two manual runs: tasks=2, LastResult = 2*10 = 20
run2 = base + "t = timerstart(t); t = timerrun(t); t = timerrun(t);"
assert val(run2 + "n = t.TasksExecuted;", "n")[0, 0] == 2
assert val(run2 + "v = t.LastResult;", "v")[0, 0] == 20
assert val(run2 + "r = t.Running;", "r") == "on"
# status struct mirrors live state even through a stale copy
stale = base + "u = t; t = timerstart(t); s = timerstatus(u);"
assert val(stale + "r = s.Running;", "r") == "on"
assert val(stale + "n = s.Name;", "n") == "job"
# stop then status off
assert val(run2 + "t = timerstop(t); r = t.Running;", "r") == "off"
# errors: run while stopped, double start, bad period, deleted
expect_error(base + "t = timerrun(t);")
expect_error(base + "t = timerstart(t); t = timerstart(t);")
expect_error("t = timer('Period', -1);")
expect_error(base + "timerdelete(t); s = timerstatus(t);")
print("phase173 ok")
