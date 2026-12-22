"""Phase 198 tests: vrptw.  Routes re-verified independently for
capacity, windows, coverage and distance."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def routes_of(e):
    return [[int(v) for v in row[0][0]] for row in e["routes"].data]


def verify(e, coords, demand, cap, windows, service=None, speed=1.0):
    coords = np.array(coords, float)
    demand = np.array([0] + list(demand), float)
    windows = np.array(windows, float)
    service = np.zeros(len(coords)) if service is None else \
        np.array([0] + list(service), float)
    seen = []
    total = 0.0
    for r in routes_of(e):
        assert r[0] == 1 and r[-1] == 1
        cust = r[1:-1]
        seen += cust
        assert sum(demand[c - 1] for c in cust) <= cap + 1e-9
        t, prev = windows[0, 0], 0
        for c in cust:
            d = np.linalg.norm(coords[prev] - coords[c - 1])
            total += d
            t += d / speed
            assert t <= windows[c - 1, 1] + 1e-9, (c, t)
            t = max(t, windows[c - 1, 0]) + service[c - 1]
            prev = c - 1
        d = np.linalg.norm(coords[prev] - coords[0])
        total += d
        t += d / speed
        assert t <= windows[0, 1] + 1e-9
    assert sorted(seen) == list(range(2, len(coords) + 1))
    assert abs(total - e["total"][0, 0]) < 1e-9
    return total


W = "[0 100; 0 100; 0 100; 0 100]"
# line customers at x=1,2,3: one route 1-2-3-4-1, distance 6
e = env(f"[routes, total, tbl, info] = vrptw([0 0; 1 0; 2 0; 3 0],"
        f"[1 1 1], 10, {W});")
assert abs(e["total"][0, 0] - 6) < 1e-9
assert routes_of(e) == [[1, 2, 3, 4, 1]]
assert e["tbl"][0, 1] == 3 and e["tbl"][0, 2] == 3
verify(e, [[0, 0], [1, 0], [2, 0], [3, 0]], [1, 1, 1], 10,
       [[0, 100]] * 4)

# capacity 2 forces two routes; best split {x=1} dist 2 plus
# {x=2,x=3} dist 6, total 8
e = env(f"[routes, total] = vrptw([0 0; 1 0; 2 0; 3 0], [1 1 1],"
        f"2, {W});")
assert abs(e["total"][0, 0] - 8) < 1e-9
assert len(routes_of(e)) == 2
verify(e, [[0, 0], [1, 0], [2, 0], [3, 0]], [1, 1, 1], 2,
       [[0, 100]] * 4)

# tight window forces order: customer at x=3 due at 3.5, customer
# at x=1 ready 10: must serve far one first, wait at near one.
# route 1->3(x=2? use coords) -- depot 0, A x=1 ready10, B x=3 due4
e = env("[routes, total, tbl] = vrptw([0 0; 1 0; 3 0], [1 1], 10,"
        "[0 100; 10 100; 0 4]);")
assert routes_of(e) == [[1, 3, 2, 1]]
assert abs(e["total"][0, 0] - 6) < 1e-9
# return time: arrive B at 3, back to A at 5, wait to 10, home 11
assert abs(e["tbl"][0, 4] - 11) < 1e-9
verify(e, [[0, 0], [1, 0], [3, 0]], [1, 1], 10,
       [[0, 100], [10, 100], [0, 4]])

# service times + speed: x=2 customer, service 5, speed 2:
# travel 1 each way, return at 1+5+1 = 7, distance 4
e = env("[routes, total, tbl] = vrptw([0 0; 2 0], [1], 10,"
        "[0 100; 0 100], 5, 'Speed', 2);")
assert abs(e["total"][0, 0] - 4) < 1e-9
assert abs(e["tbl"][0, 4] - 7) < 1e-9

# two clusters: east x=10,11 and west x=-10,-11, capacity 2:
# routes {10,11} dist 22 and {-10,-11} dist 22, total 44
e = env("[routes, total] = vrptw([0 0; 10 0; 11 0; -10 0; -11 0],"
        "[1 1 1 1], 2, [0 1000; 0 1000; 0 1000; 0 1000; 0 1000]);")
assert abs(e["total"][0, 0] - 44) < 1e-9
verify(e, [[0, 0], [10, 0], [11, 0], [-10, 0], [-11, 0]],
       [1, 1, 1, 1], 2, [[0, 1000]] * 5)

# window makes one route infeasible though capacity allows:
# A x=5 due 5, B x=-5 due 5: each needs its own vehicle (serving
# one first reaches the other at 15 > 5).  Two routes, dist 20.
e = env("[routes, total] = vrptw([0 0; 5 0; -5 0], [1 1], 10,"
        "[0 100; 0 5; 0 5]);")
assert len(routes_of(e)) == 2 and abs(e["total"][0, 0] - 20) < 1e-9
verify(e, [[0, 0], [5, 0], [-5, 0]], [1, 1], 10,
       [[0, 100], [0, 5], [0, 5]])

errs = 0
for bad in ("[r, t] = vrptw([0 0; 5 0], [11], 10, [0 100; 0 100]);",
            "[r, t] = vrptw([0 0; 5 0], [1], 10, [0 100; 0 4]);",
            "[r, t] = vrptw([0 0; 1 0; 2 0], [1 1], 1,"
            "[0 100; 0 100; 0 100], 0, 'Vehicles', 1);",
            "[r, t] = vrptw([0 0; 1 0], [1], 10, [0 100; 50 40]);",
            "[r, t] = vrptw([0 0; 1 0], [1 1 1], 10,"
            "[0 100; 0 100]);"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase198 vrptw: all tests passed")
