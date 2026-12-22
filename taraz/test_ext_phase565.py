#!/usr/bin/env python3
"""Phase 565 tests: aps. Hand-computed dispatch schedules."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Single machine, proc [3 2 4], due [5 4 10]: order 2,1,3 gives
# completions [5 2 9], zero tardiness, makespan 9.
src = ("[sched, info] = aps([1; 1; 1], [3; 2; 4], 'Due', [5 4 10], "
       "'Weight', [1 10 1]); ")
assert np.allclose(val(src + "x = info.completion;", "x").ravel(), [5, 2, 9])
assert abs(float(val(src + "x = info.weightedTardiness;", "x")[0, 0])) < 1e-9
assert abs(float(val(src + "x = info.makespan;", "x")[0, 0]) - 9) < 1e-9
sched = val(src + "x = sched;", "x")
assert sched.shape == (3, 5)
assert list(sched[:, 0]) == [2, 1, 3]          # job order by start

# Two machines, crossing routings: job1 M1(2)->M2(3), job2 M2(1)->M1(1).
# t=0 both first ops start; job2 waits for M1 until t=2.
# Completions [5 3], makespan 5.
src = "[sched, info] = aps([1 2; 2 1], [2 3; 1 1]); "
assert np.allclose(val(src + "x = info.completion;", "x").ravel(), [5, 3])
assert abs(float(val(src + "x = info.makespan;", "x")[0, 0]) - 5) < 1e-9

# Release time is honoured.
src = "[sched, info] = aps(1, 2, 'Release', 5); "
sched = val(src + "x = sched;", "x")
assert np.allclose(sched.ravel(), [1, 1, 1, 5, 7])

# Forced SPT rule: proc [5;1] -> job 2 first, completions [6 1].
src = "[sched, info] = aps([1; 1], [5; 1], 'Due', [6 100], 'Rule', 'spt'); "
assert val(src + "x = info.chosenRule;", "x") == "spt"
assert np.allclose(val(src + "x = info.completion;", "x").ravel(), [6, 1])

# Best rule beats EDD: proc [4;4], due [4;5], weight [1;100].
# EDD order 1,2 -> weighted tardiness 100*3=300; putting job 2 first
# -> 1*4=4. The best rule must find 4.
src = ("[sched, info] = aps([1; 1], [4; 4], 'Due', [4 5], "
       "'Weight', [1 100]); ")
assert abs(float(val(src + "x = info.weightedTardiness;", "x")[0, 0]) - 4) < 1e-9
table = val(src + "x = info.ruleTable;", "x")
assert table.shape == (5, 4)
assert abs(table[0, 0] - 300) < 1e-9           # edd row

# Setup times add to processing: setup 1 + proc 2 = finish 3.
src = "[sched, info] = aps(1, 2, 'Setup', 1); "
assert abs(float(val(src + "x = info.makespan;", "x")[0, 0]) - 3) < 1e-9

# Feasibility audit on a larger fixed instance: no machine overlap,
# precedence respected, every operation scheduled once.
seq = "[1 2 3; 2 1 3; 3 1 2; 1 3 2]"
proc = "[3 2 4; 2 5 1; 4 1 3; 2 2 2]"
src = f"[sched, info] = aps({seq}, {proc}, 'Due', [12 11 13 10]); "
sched = val(src + "x = sched;", "x")
assert sched.shape == (12, 5)
for m in (1, 2, 3):
    rows = sched[sched[:, 2] == m]
    rows = rows[np.argsort(rows[:, 3])]
    assert np.all(rows[1:, 3] >= rows[:-1, 4] - 1e-9), m
for j in (1, 2, 3, 4):
    rows = sched[sched[:, 0] == j]
    rows = rows[np.argsort(rows[:, 1])]
    assert list(rows[:, 1]) == [1, 2, 3]
    assert np.all(rows[1:, 3] >= rows[:-1, 4] - 1e-9), j

expect_error("[s, i] = aps([1 2], [1]);")                    # shape
expect_error("[s, i] = aps(1, 0);")                          # zero proc
expect_error("[s, i] = aps([1; 1], [2; 3], 'Rule', 'fifo');")
expect_error("[s, i] = aps([1; 1], [2; 3], 'Weight', [1 0]);")
print("phase 565 aps: all tests passed")
