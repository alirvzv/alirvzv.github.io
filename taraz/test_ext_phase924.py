#!/usr/bin/env python3
"""Phase 924 tests: insnsched.  Chain, width limit and
critical-path priority, all hand-scheduled."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    starts = [float(v) for v in env["starts"][0]]
    return starts, env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Help example: 1,2 feed 3; latencies 2,1,1; width 2.
# Cycle0: issue 1,2.  3 ready at max(0+2,0+1)=2.  Makespan 3,
# critical path 2+1=3.
starts, info = run("[starts, info] = insnsched("
                   "[0 0 1;0 0 1;0 0 0], [2 1 1], 2);")
assert starts == [0, 0, 2]
assert float(info["makespan"][0, 0]) == 3
assert float(info["criticalPath"][0, 0]) == 3
# Chain latencies 2,3,1: starts 0,2,5 makespan 6.
starts, info = run("[starts, info] = insnsched("
                   "[0 1 0;0 0 1;0 0 0], [2 3 1]);")
assert starts == [0, 2, 5]
assert float(info["makespan"][0, 0]) == 6
# Width 1, three independent unit instructions: one per cycle.
starts, info = run("[starts, info] = insnsched(zeros(3), "
                   "[1 1 1], 1);")
assert starts == [0, 1, 2]
assert float(info["makespan"][0, 0]) == 3
assert float(info["criticalPath"][0, 0]) == 1
# Priority: 1->3 (lat 1,1), 2 independent lat 5, width 1
# (one issue slot per cycle; latency does not block issuing).
# Heights: h1=2, h2=5, h3=1, so 2 issues first at 0, then 1
# at 1, then 3 at 2 (ready when 1 finishes); makespan is
# max(0+5, 2+1) = 5.  Issuing 1 first would start 2 at 1 and
# stretch the makespan to 6, so priority decides.
starts, info = run("[starts, info] = insnsched("
                   "[0 0 1;0 0 0;0 0 0], [1 5 1], 1);")
assert starts == [1, 0, 2]
assert float(info["makespan"][0, 0]) == 5
assert [float(v) for v in info["height"][0]] == [2, 5, 1]
# Diamond with latencies 1,2,3,1 width 2: 1@0, 2@1,3@1,
# 4 ready at max(1+2,1+3)=4, makespan 5 = critical 1+3+1.
starts, info = run("[starts, info] = insnsched("
                   "[0 1 1 0;0 0 0 1;0 0 0 1;0 0 0 0], "
                   "[1 2 3 1], 2);")
assert starts == [0, 1, 1, 4]
assert float(info["makespan"][0, 0]) == 5
assert float(info["criticalPath"][0, 0]) == 5
expect_error("[starts, info] = insnsched([0 1;1 0], [1 1]);")
expect_error("[starts, info] = insnsched([0 1;0 0], [1 0]);")
expect_error("[starts, info] = insnsched([0 1;0 0], [1 1 1]);")
print("phase 924 insnsched: all tests passed")
