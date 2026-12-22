#!/usr/bin/env python3
"""Phase 861 tests: minimaxregret.  All values hand-computed."""
from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [float(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# P = [10 0; 6 6; 0 10]: best per state is 10,10 so regret rows
# are [0 10], [4 4], [10 0]; max regret [10 4 10] -> action 2.
choice, info = run(
    "[choice, info] = minimaxregret([10 0; 6 6; 0 10]);", "choice")
assert float(choice[0, 0]) == 2
assert row(info["maxRegret"]) == [10, 4, 10]
assert [[float(v) for v in r] for r in info["regret"]] == \
    [[0, 10], [4, 4], [10, 0]]
assert row(info["worstCase"]) == [0, 6, 0]
assert field(info, "maximinChoice") == 2
assert row(info["bestCase"]) == [10, 6, 10]
assert field(info, "maximaxChoice") == 1      # tie -> lowest index
assert row(info["laplace"]) == [5, 6, 5]
assert field(info, "laplaceChoice") == 2
assert row(info["hurwicz"]) == [5, 6, 5]      # alpha = 0.5
assert field(info, "hurwiczChoice") == 2
# Full optimism: Hurwicz = maximax, tie -> action 1.
choice, info = run(
    "[choice, info] = minimaxregret([10 0; 6 6; 0 10], 1);", "choice")
assert row(info["hurwicz"]) == [10, 6, 10]
assert field(info, "hurwiczChoice") == 1
assert float(choice[0, 0]) == 2               # regret unchanged
# Cost mode: C = [0 10; 4 4; 10 0], cheapest per state is 0,0,
# regret = C itself, max regret [10 4 10] -> action 2; worst
# costs [10 4 10] reported in cost units.
choice, info = run(
    "[choice, info] = minimaxregret([0 10; 4 4; 10 0], 'cost');",
    "choice")
assert float(choice[0, 0]) == 2
assert row(info["maxRegret"]) == [10, 4, 10]
assert row(info["worstCase"]) == [10, 4, 10]
assert field(info, "maximinChoice") == 2
assert info["mode"] == "cost"
# A dominating action wins every criterion.
choice, info = run(
    "[choice, info] = minimaxregret([5 5; 1 9; 9 1]);", "choice")
# regret: state bests 9,9 -> rows [4 4],[8 0],[0 8], max [4 8 8]
assert float(choice[0, 0]) == 1
assert row(info["maxRegret"]) == [4, 8, 8]
expect_error("[choice, info] = minimaxregret([1 2], 1.5);")
expect_error("[choice, info] = minimaxregret([1 2], 'risk');")
expect_error("[choice, info] = minimaxregret('x');")
print("phase 861 minimaxregret: all tests passed")
