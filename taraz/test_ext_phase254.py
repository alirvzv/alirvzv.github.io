"""Phase 254 tests: maxflow2 Edmonds-Karp max flow / min cut."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Source arcs total 5 and sink arcs total 5, so flow = 5; the min cut
# {1}|{2,3,4} has capacity 3+2 = 5.
src = ("[flow, F, cs, ct, info] = "
       "maxflow2([0 3 2 0; 0 0 1 2; 0 0 0 3; 0 0 0 0], 1, 4);"
       "cut = info.cutCapacity;")
e = env(src)
assert e["flow"].tolist() == [[5.0]]
assert e["cs"].tolist() == [[1.0]]
assert e["ct"].tolist() == [[2.0, 3.0, 4.0]]
assert e["cut"].tolist() == [[5.0]]
F = e["F"].tolist()
assert F[0][1] == 3.0 and F[0][2] == 2.0 and F[2][3] == 3.0

# Bottleneck: 1->2 (10), 2->3 (3), 1->3 (2): flow = 3+2 = 5.
e = env("[flow, F] = maxflow2([0 10 2; 0 0 3; 0 0 0], 1, 3);")
assert e["flow"].tolist() == [[5.0]]
assert e["F"].tolist()[1][2] == 3.0

# Antiparallel arcs: 1->2 (5), 2->1 (5), 2->3 (4): flow = 4 and the
# reverse arc carries nothing.
e = env("[flow, F] = maxflow2([0 5 0; 5 0 4; 0 0 0], 1, 3);")
assert e["flow"].tolist() == [[4.0]]
assert e["F"].tolist()[1][0] == 0.0

# No path: flow 0, cut is the reachable side.
e = env("[flow, F, cs, ct] = maxflow2([0 1 0; 0 0 0; 0 0 0], 1, 3);")
assert e["flow"].tolist() == [[0.0]]
assert e["cs"].tolist() == [[1.0, 2.0]]
assert e["ct"].tolist() == [[3.0]]

# Errors: s == t, negative capacity, node out of range, Inf capacity.
expect_error("maxflow2([0 1; 0 0], 1, 1);")
expect_error("maxflow2([0 -1; 0 0], 1, 2);")
expect_error("maxflow2([0 1; 0 0], 1, 3);")
expect_error("maxflow2([0 inf; 0 0], 1, 2);")

print("test_ext_phase254: OK")
