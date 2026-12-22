#!/usr/bin/env python3
"""Phase 851 tests: leaguetable. Tables computed by hand."""
from mr import run_source, EvalError


def run(src, var="table"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Head-to-head beats overall goal difference:
# 1 beats 2 (1-0); 2 thrashes 3 (5-0); 3 beats 1 (1-0);
# 1 beats 3 (2-0); 2-1 draw; 3 loses 0-1 to 2.
# Points: 1: 7, 2: 7, 3: 3.  Overall GD: 2 has +5, 1 has +2,
# but head-to-head 1 took 4 points off 2, so 1 ranks first.
table, info = run(
    "[table, info] = leaguetable([1 2 1 0; 2 3 5 0; 3 1 1 0; "
    "1 3 2 0; 2 1 0 0; 3 2 0 1], 3);")
assert list(info["order"][0]) == [1, 2, 3]
assert table.tolist() == [
    [1, 4, 2, 1, 1, 3, 1, 2, 7],
    [2, 4, 2, 1, 1, 6, 1, 5, 7],
    [3, 4, 1, 0, 3, 1, 8, -7, 3]]
assert info["headToHeadPoints"][0, 1] == 4
assert info["headToHeadPoints"][1, 0] == 1
# Clear points order, no ties.
table, info = run(
    "[table, info] = leaguetable([1 2 3 0; 1 3 2 1; 2 3 1 1], 3);")
assert list(info["order"][0]) == [1, 2, 3] or \
    list(info["order"][0]) == [1, 3, 2]
# 2 and 3 both 1 point, drew head-to-head 1-1: overall GD
# decides, 3 (-1) above 2 (-3).
assert list(info["order"][0]) == [1, 3, 2]
assert table[0].tolist() == [1, 2, 2, 0, 0, 5, 1, 4, 6]
# Three-way tie resolved by mini-league GD:
# 1-2: 3-0, 2-3: 1-0, 3-1: 1-0, and all beat 4 by 1-0.
# All of 1,2,3 have 6 points; mini GD: 1:+2, 3:0, 2:-2.
table, info = run(
    "[table, info] = leaguetable([1 2 3 0; 2 3 1 0; 3 1 1 0; "
    "1 4 1 0; 2 4 1 0; 3 4 1 0], 4);")
assert list(info["order"][0]) == [1, 3, 2, 4]
# Old 2-points-for-a-win system.
table, info = run(
    "[table, info] = leaguetable([1 2 1 0; 2 3 0 0; 1 3 0 0], "
    "3, 2, 1);")
assert table[0].tolist() == [1, 2, 1, 1, 0, 1, 0, 1, 3]
assert info["pointsWin"][0, 0] == 2
# Team with no matches ranks by the overall criteria (GD 0).
table, info = run("[table, info] = leaguetable([1 2 0 5], 3);")
assert list(info["order"][0]) == [2, 3, 1]
assert table[1].tolist() == [3, 0, 0, 0, 0, 0, 0, 0, 0]
expect_error("[table, info] = leaguetable([1 1 1 0], 3);")
expect_error("[table, info] = leaguetable([1 4 1 0], 3);")
expect_error("[table, info] = leaguetable([1 2 -1 0], 3);")
expect_error("[table, info] = leaguetable([1 2 1 0], 3, 1, 1);")
print("phase 851 leaguetable: all tests passed")
