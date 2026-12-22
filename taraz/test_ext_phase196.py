"""Phase 196 tests: clsp MILP, hand-computed optima."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


# one item, demand 10+10, setup 100, holding 1: one batch of 20 in
# period 1 costs 100 + 10 holding = 110 < two setups (200)
e = env("[X, Y, total, info] = clsp([10 10], 100, 1, 1000);")
assert abs(e["total"][0, 0] - 110) < 1e-6
assert np.allclose(e["X"], [[20, 0]])
assert np.allclose(e["Y"], [[1, 0]])
assert np.allclose(e["info"].data[0][0]["Inventory"], [[10, 0]])

# cheap setup, dear holding: setup 5, holding 10 -> lot-for-lot,
# cost 2*5 = 10, no inventory
e = env("[X, Y, total] = clsp([10 10], 5, 10, 1000);")
assert abs(e["total"][0, 0] - 10) < 1e-6
assert np.allclose(e["X"], [[10, 10]])
assert np.allclose(e["Y"], [[1, 1]])

# capacity binds: demand [10 20], cap 15/period: period 2 alone
# cannot cover 20, so 5 must be pre-built: x = [15 15], two
# setups + holding 5 = 205
e = env("[X, Y, total] = clsp([10 20], 100, 1, 15);")
assert abs(e["total"][0, 0] - 205) < 1e-6
assert np.allclose(e["X"], [[15, 15]])

# setup time eats capacity: cap 12, setup time 2, unit time 1:
# one batch needs 20+2 > 12 in p1, so split: x1 <= 10 (12-2),
# x1 >= 10 for demand 1 -> x = [10 10], setups both, cost 200
e = env("[X, Y, total, info] = clsp([10 10], 100, 1, 12,"
        "'SetupTime', 2);")
assert abs(e["total"][0, 0] - 200) < 1e-6
assert np.allclose(e["X"], [[10, 10]])
assert np.allclose(e["info"].data[0][0]["CapacityUse"], [[12, 12]])

# two items sharing capacity: each demand [10 10], setup 100,
# holding 1.  Both batching in p1 loads 40.  At cap 30 one item
# batches (20) and the other goes lot-for-lot (10+10): 3 setups
# + holding 10 = 310.  At cap 25 that load (30) is infeasible and
# any 3-setup plan needs a full batch, so lot-for-lot for both:
# 4 setups = 400.
e = env("[X, Y, total] = clsp([10 10; 10 10], 100, 1, 30);")
assert abs(e["total"][0, 0] - 310) < 1e-6
assert e["Y"].sum() == 3
assert (e["X"].sum(axis=0) <= 30 + 1e-9).all()
e = env("[X, Y, total] = clsp([10 10; 10 10], 100, 1, 25);")
assert abs(e["total"][0, 0] - 400) < 1e-6
assert np.allclose(e["X"], [[10, 10], [10, 10]])
assert np.allclose(e["X"].sum(axis=1), [20, 20])

# initial inventory: stock 10 covers period 1; one setup in p2 for
# period 2 demand 10 (holding the batch from p1 would add holding)
e = env("[X, Y, total] = clsp([10 10], 100, 1, 1000,"
        "'InitialInventory', 10);")
assert abs(e["total"][0, 0] - 100) < 1e-6
assert np.allclose(e["X"], [[0, 10]])

# backlog option: capacity 0 in period 1 (cap vector [0 100]),
# backlog cost 3/unit: make 20 in p2, backlog 10 in p1:
# setup 100 + backlog 30 = 130
e = env("[X, Y, total, info] = clsp([10 10], 100, 1, [0 100],"
        "'BacklogCost', 3);")
assert abs(e["total"][0, 0] - 130) < 1e-6
assert np.allclose(e["X"], [[0, 20]])
assert np.allclose(e["info"].data[0][0]["Backlog"], [[10, 0]])

# per-item setup costs: item1 setup 1000 (batch), item2 setup 1
# (lot-for-lot), holding 1 each, capacity ample:
# cost = (1000 + 10) + 2 = 1012
e = env("[X, Y, total] = clsp([10 10; 10 10], [1000; 1], 1, 1000);")
assert abs(e["total"][0, 0] - 1012) < 1e-6
assert np.allclose(e["Y"], [[1, 0], [1, 1]])

errs = 0
for bad in ("[X, Y, t] = clsp([10 10], 100, 1, 5);",   # infeasible cap
            "[X, Y, t] = clsp([-1 10], 100, 1, 100);",
            "[X, Y, t] = clsp([10 10; 5 5], [1; 2; 3], 1, 100);",
            "[X, Y, t] = clsp([10 10], 100, 1, [10 10 10]);",
            "[X, Y, t] = clsp([10 10], 100, 1, 100, 'Bogus', 1);"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase196 clsp: all tests passed")
