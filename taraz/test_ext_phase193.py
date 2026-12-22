"""Phase 193 tests: minspantree + toposort, hand-computed."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


# triangle 1-2 (1), 2-3 (2), 1-3 (4): MST = 1+2 = 3
e = env("[T, total, E, info] = minspantree([0 1 4; 1 0 2; 4 2 0]);")
assert e["total"][0, 0] == 3
assert np.allclose(e["T"], [[0, 1, 0], [1, 0, 2], [0, 2, 0]])
assert e["E"].shape == (2, 3) and e["E"][:, 2].sum() == 3
assert e["info"].data[0][0]["NumComponents"][0, 0] == 1

# square cycle 1-2-3-4-1 weights 1,2,3,4 plus diagonal 1-3 weight 10:
# MST picks 1,2,3 = 6
e = env("A = [0 1 10 4; 1 0 2 0; 10 2 0 3; 4 0 3 0];"
        "[T, total] = minspantree(A);")
assert e["total"][0, 0] == 6
assert np.count_nonzero(e["T"]) == 6        # 3 edges, symmetric

# disconnected: two edges (1-2 w5, 3-4 w7) + isolated 5 -> forest,
# total 12, 3 components
e = env("A = zeros(5); A(1,2) = 5; A(2,1) = 5; A(3,4) = 7; A(4,3) = 7;"
        "[T, total, E, info] = minspantree(A);")
assert e["total"][0, 0] == 12 and e["E"].shape == (2, 3)
d = e["info"].data[0][0]
assert d["NumComponents"][0, 0] == 3 and bool(d["IsForest"][0, 0])

# one-sided entries are completed; Inf means no edge
e = env("[T, total] = minspantree([0 3 inf; 0 0 1; inf 0 0]);")
assert e["total"][0, 0] == 4

# single node: empty tree
e = env("[T, total, E] = minspantree(0);")
assert e["total"][0, 0] == 0 and e["E"].shape[0] == 0

# toposort diamond 1->{2,3}->4: order 1 2 3 4, levels 1 2 2 3
e = env("[o, lv] = toposort([0 1 1 0; 0 0 0 1; 0 0 0 1; 0 0 0 0]);")
assert list(e["o"][0]) == [1, 2, 3, 4]
assert list(e["lv"][0]) == [1, 2, 2, 3]

# chain 3->1->2 plus free node 4: smallest-first Kahn gives
# ready {3,4} -> 3, then ready {1,4} -> 1, then {2,4} -> 2, 4
e = env("A = zeros(4); A(3,1) = 1; A(1,2) = 1;"
        "[o, lv] = toposort(A);")
assert list(e["o"][0]) == [3, 1, 2, 4]
assert list(e["lv"][0]) == [1, 2, 3, 1]

# order really respects every edge on a denser DAG
e = env("A = [0 1 1 0 0; 0 0 1 1 0; 0 0 0 1 1; 0 0 0 0 1;"
        "     0 0 0 0 0]; [o, lv] = toposort(A);")
pos = {int(v): i for i, v in enumerate(e["o"][0])}
A = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1],
              [0, 0, 0, 0, 1], [0, 0, 0, 0, 0]])
assert all(pos[i + 1] < pos[j + 1]
           for i in range(5) for j in range(5) if A[i, j])
assert list(e["lv"][0]) == [1, 2, 3, 4, 5]   # 1-2-3-4-5 chain exists

errs = 0
for bad in ("[o, lv] = toposort([0 1 0; 0 0 1; 1 0 0]);",   # cycle
            "[o, lv] = toposort([1 0; 0 0]);",               # self loop
            "[T, t] = minspantree([0 1 2; 3 0 1; 2 1 0]);",  # asymmetric
            "[T, t] = minspantree([0 -1; -1 0]);",
            "[o, lv] = toposort([0 1; 0]);"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase193 minspantree/toposort: all tests passed")
