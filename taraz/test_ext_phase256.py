"""Phase 256 tests: mstkruskal Kruskal + Prim spanning forest."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Edges: 2-3 (1), 1-3 (2), 1-2 (4), 2-4 (5), 3-4 (8).
# Kruskal takes 1, 2, 5 -> total 8, one component.
W = "[0 4 2 inf; 4 0 1 5; 2 1 0 8; inf 5 8 0]"
e = env(f"[T, total, edges, ncomp] = mstkruskal({W});")
assert e["total"].tolist() == [[8.0]]
assert e["ncomp"].tolist() == [[1.0]]
assert e["edges"].tolist() == [[2.0, 3.0, 1.0], [1.0, 3.0, 2.0],
                                [2.0, 4.0, 5.0]]
T = e["T"].tolist()
assert T[1][2] == 1.0 and T[2][1] == 1.0 and T[0][3] == float("inf")

# Prim on the same graph: same total weight (edges may be ordered
# differently), same component count.
e = env(f"[T, total, edges, ncomp, info] = mstkruskal({W}, 'prim');"
        "meth = info.method;")
assert e["total"].tolist() == [[8.0]]
assert e["ncomp"].tolist() == [[1.0]]
assert e["meth"] == "prim"
assert sorted(row[2] for row in e["edges"].tolist()) == [1.0, 2.0, 5.0]

# Disconnected graph: two components, forest of 2 edges, total 3+4 = 7.
W2 = "[0 3 inf inf; 3 0 inf inf; inf inf 0 4; inf inf 4 0]"
for method in ("kruskal", "prim"):
    e = env(f"[T, total, edges, ncomp] = mstkruskal({W2}, '{method}');")
    assert e["total"].tolist() == [[7.0]], method
    assert e["ncomp"].tolist() == [[2.0]], method
    assert len(e["edges"].tolist()) == 2, method

# Zero-weight edge is real; one-sided Inf still defines the edge.
e = env("[T, total, edges, ncomp] = mstkruskal([0 0 inf; inf 0 2; inf inf 0]);")
assert e["total"].tolist() == [[2.0]]
assert e["ncomp"].tolist() == [[1.0]]

# Single node: no edges, total 0, one component.
e = env("[T, total, edges, ncomp] = mstkruskal([0]);")
assert e["total"].tolist() == [[0.0]]
assert e["ncomp"].tolist() == [[1.0]]
assert e["edges"].size == 0

# Errors: asymmetric finite weights, negative weight, unknown method.
expect_error("mstkruskal([0 1; 2 0]);")
expect_error("mstkruskal([0 -1; -1 0]);")
expect_error("mstkruskal([0 1; 1 0], 'boruvka');")

print("test_ext_phase256: OK")
