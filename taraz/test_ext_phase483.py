#!/usr/bin/env python3
"""Phase 483 tests: coursetimetabling vs brute-force assignments."""
import itertools
import random

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def brute(lectures, students, room_cap, conflict, S, slot_cost):
    C, R = len(lectures), len(room_cap)
    best = float("inf")
    for flat in itertools.product(range(R + 1), repeat=C * S):
        assign = [flat[c * S:(c + 1) * S] for c in range(C)]
        ok = True
        cost = 0.0
        for c in range(C):
            if sum(1 for s in range(S) if assign[c][s] > 0) \
                    != lectures[c]:
                ok = False
            for s in range(S):
                r = assign[c][s]
                if r > 0:
                    if room_cap[r - 1] < students[c]:
                        ok = False
                    cost += room_cap[r - 1] - students[c] \
                        + slot_cost[s]
        for s in range(S):
            rooms = [assign[c][s] for c in range(C) if assign[c][s] > 0]
            if len(rooms) != len(set(rooms)):
                ok = False
            for i in range(C):
                for j in range(i + 1, C):
                    if conflict[i][j] > 0 and assign[i][s] > 0 \
                            and assign[j][s] > 0:
                        ok = False
        if ok:
            best = min(best, cost)
    return best


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


def vstr(v):
    return "[" + " ".join(str(x) for x in v) + "]"


# Hand case: course1 30 students fits room1 (30) exactly, course2 45
# needs room2 (50), course3 20 in room1 wastes 10.  Lectures 2,2,1:
# wasted = 0+0 + 5+5 + 10 = 20 if conflicts allow; conflict chain
# 1-2-3 with 4 slots and 2 rooms: slots can hold {1,3} or {2} etc.
# Feasible: s1: 1(r1),3(r2 waste30) worse; better s1:1, s2:2,
# s3:1+3? conflict 1-3? No, conflict is 1-2 and 2-3 only, so
# s3: 1(r1)+3(r2) waste 30; or 3 alone in r1 waste10 in its own
# slot: s1:1, s2:2, s3:1, s4:2+? 3 conflicts 2 so s5 needed --
# only 4 slots.  Try s1: 1(r1)+3(r2)=30, s2: 2(r2)=5, s3: 1(r1)=0,
# s4: 2(r2)=5 total 40.  Or s1: 3(r1)=10, s2: 1(r1)... 1 and 2
# conflict: s2:1, s3:2, s4:1 -- course2 needs 2 lectures, only
# s3 free (s1 has 3, conflict 2-3; s2,s4 have 1).  So optimum 40?
# Brute force in the random loop pattern confirms via same code path
# below with this instance.
lectures, students, room_cap = [2, 2, 1], [30, 45, 20], [30, 50]
conflict = [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
want = brute(lectures, students, room_cap, conflict, 4, [0] * 4)
src = ("[a, info] = coursetimetabling([2 2 1], [30 45 20], [30 50], "
       "[0 1 0; 1 0 1; 0 1 0], 4); ")
assert num(src + "x = info.cost;") == want
assert num(src + "x = info.violations;") == 0
# Infeasible: 2 conflicting courses, 1 slot, plenty of rooms.
src = ("[a, info] = coursetimetabling([1 1], [10 10], [20 20], "
       "[0 1; 1 0], 1); ")
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is False
rng = random.Random(483)
for trial in range(6):
    C, S, R = 3, 3, 2
    lectures = [rng.randint(1, 2) for _ in range(C)]
    students = [rng.choice([15, 25, 40]) for _ in range(C)]
    room_cap = [30, 50]
    conflict = [[0] * C for _ in range(C)]
    for i in range(C):
        for j in range(i + 1, C):
            conflict[i][j] = conflict[j][i] = rng.choice([0, 1])
    slot_cost = [0, 1, 3]
    src = (f"[a, info] = coursetimetabling({vstr(lectures)}, "
           f"{vstr(students)}, {vstr(room_cap)}, {mstr(conflict)}, "
           f"{S}, {vstr(slot_cost)}); ")
    want = brute(lectures, students, room_cap, conflict, S, slot_cost)
    feasible = bool(val(src + "x = info.feasible;", "x")[0, 0])
    if want == float("inf"):
        assert not feasible, trial
        continue
    assert feasible
    assert abs(num(src + "x = info.cost;") - want) < 1e-9, \
        (trial, want)
    assert num(src + "x = info.violations;") == 0
expect_error("[a, i] = coursetimetabling([5], [10], [20], [0], 3);")
expect_error("[a, i] = coursetimetabling([1], [60], [20], [0], 3);")
expect_error("[a, i] = coursetimetabling([1 1], [10], [20], "
             "[0 0; 0 0], 3);")
print("phase 483 coursetimetabling: all tests passed")
