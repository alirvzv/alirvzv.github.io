"""Phase 197 tests: rcpspsched priority rules + justification.
Feasibility (precedence + capacity) is re-checked independently."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def check_feasible(start, dur, preds, demand, cap):
    start = np.asarray(start, dtype=float).ravel()
    for j, ps in enumerate(preds):
        for p in ps:
            assert start[j] >= start[p] + dur[p], (j, p)
    ms = int(max(start + np.array(dur)))
    prof = np.zeros((ms, len(cap)))
    for j in range(len(dur)):
        prof[int(start[j]):int(start[j]) + dur[j]] += demand[j]
    assert (prof <= np.array(cap)[None, :]).all()
    return ms


# no resource pressure: chain 1->3, 2->4, durations 2 2 3 1,
# cap 10: starts 0 0 2 2, makespan 5 = CPM bound
e = env("[s, ms, prof, info] = rcpspsched([2 2 3 1], [0;0;1;2],"
        "[1;1;1;1], 10);")
assert list(e["s"][0]) == [0, 0, 2, 2] and e["ms"][0, 0] == 5
assert e["info"].data[0][0]["CpmBound"][0, 0] == 5
assert e["prof"].shape == (5, 1)

# resource binds: two parallel activities dur 2 demand 2 each,
# cap 3 -> cannot overlap: makespan 4 (CPM bound 2, resource
# bound ceil(8/3) = 3)
e = env("[s, ms, prof, info] = rcpspsched([2 2], [0;0], [2;2], 3);")
assert e["ms"][0, 0] == 4
assert sorted(e["s"][0]) == [0, 2]
d = e["info"].data[0][0]
assert d["CpmBound"][0, 0] == 2 and d["ResourceBound"][0, 0] == 3
assert d["LowerBound"][0, 0] == 3
check_feasible(e["s"][0], [2, 2], [[], []], [[2], [2]], [3])

# classic: 1,2 parallel (dur2, dem2), 3 after 1 (dur3 dem1),
# 4 after 2 (dur1 dem1), cap 3.  1 and 2 cannot overlap (2+2>3).
# Schedule 1:[0,2) 3:[2,5) with 2:[2,4) (dem 1+2=3 ok) 4:[4,5):
# makespan 5 = CPM bound (2+3).  Any rule + justification finds 5.
e = env("[s, ms] = rcpspsched([2 2 3 1], [0;0;1;2], [2;2;1;1], 3);")
assert e["ms"][0, 0] == 5
check_feasible(e["s"][0], [2, 2, 3, 1], [[], [], [0], [1]],
               [[2], [2], [1], [1]], [3])

# each named rule runs and stays feasible on the same instance
for rule in ("lft", "lst", "mtslk", "grpw", "lpt", "spt"):
    e = env(f"[s, ms] = rcpspsched([2 2 3 1], [0;0;1;2],"
            f"[2;2;1;1], 3, 'Rule', '{rule}');")
    assert e["ms"][0, 0] >= 5
    check_feasible(e["s"][0], [2, 2, 3, 1], [[], [], [0], [1]],
                   [[2], [2], [1], [1]], [3])

# adjacency-matrix and cell-list predecessor forms agree
e = env("A = [0 0 1 0; 0 0 0 1; 0 0 0 0; 0 0 0 0];"
        "[s1, m1] = rcpspsched([2 2 3 1], A, [2;2;1;1], 3);"
        "[s2, m2] = rcpspsched([2 2 3 1], {[], [], 1, 2},"
        "[2;2;1;1], 3);")
assert e["m1"][0, 0] == e["m2"][0, 0] == 5

# two resources: act1 dem (2,0), act2 dem (0,2), act3 dem (1,1)
# after both; cap (2,2): 1 and 2 parallel, 3 after: ms = 2+2 = 4
e = env("[s, ms, prof] = rcpspsched([2 2 2], [0;0;1],"
        "[2 0; 0 2; 1 1], [2 2]);")
# note pred row for act3 lists only 1 in [0;0;1]; use full form:
e = env("[s, ms, prof] = rcpspsched([2 2 2], [0 0; 0 0; 1 2],"
        "[2 0; 0 2; 1 1], [2 2]);")
assert e["ms"][0, 0] == 4 and list(e["s"][0]) == [0, 0, 2]
assert e["prof"].shape == (4, 2)

# zero-duration dummy sink after everything
e = env("[s, ms] = rcpspsched([3 0], [0;1], [1;0], 1);")
assert list(e["s"][0]) == [0, 3] and e["ms"][0, 0] == 3

# restarts are deterministic under a fixed seed and never worse
src = ("[s, ms] = rcpspsched([3 2 4 2 3 1], [0;0;1;2;3;4],"
       "[2;2;1;2;1;1], 3, 'Restarts', 200, 'Seed', 7);")
e1, e2 = env(src), env(src)
assert e1["ms"][0, 0] == e2["ms"][0, 0]
assert list(e1["s"][0]) == list(e2["s"][0])
check_feasible(e1["s"][0], [3, 2, 4, 2, 3, 1],
               [[], [], [0], [1], [2], [3]],
               [[2], [2], [1], [2], [1], [1]], [3])
e0 = env("[s, ms] = rcpspsched([3 2 4 2 3 1], [0;0;1;2;3;4],"
         "[2;2;1;2;1;1], 3);")
assert e1["ms"][0, 0] <= e0["ms"][0, 0]

errs = 0
for bad in ("[s, ms] = rcpspsched([2 2], [0;1], [4;1], 3);",  # dem>cap
            "[s, ms] = rcpspsched([2 2], [2;1], [1;1], 3);",  # cycle
            "[s, ms] = rcpspsched([2 -1], [0;0], [1;1], 3);",
            "[s, ms] = rcpspsched([2 2], [0;0], [1;1], 3,"
            "'Rule', 'fifo');",
            "[s, ms] = rcpspsched([2 2], [0;5], [1;1], 3);"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase197 rcpspsched: all tests passed")
