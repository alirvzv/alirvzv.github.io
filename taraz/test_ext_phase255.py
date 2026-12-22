"""Phase 255 tests: shortestpath Dijkstra + Bellman-Ford."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Direct 1->4 costs 4; 1->2->3->4 costs 1+2+1 = 4 too, but dist to 3 is 3
# via 2. Path to 3 must be [1 2 3].
W = "[0 1 inf 4; inf 0 2 inf; inf inf 0 1; inf inf inf 0]"
e = env(f"[dist, path, pred, info] = shortestpath({W}, 1, 3);"
        "meth = info.method;")
assert e["dist"].tolist() == [[0.0, 1.0, 3.0, 4.0]]
assert e["path"].tolist() == [[1.0, 2.0, 3.0]]
assert e["pred"].tolist()[0][2] == 2.0
assert e["meth"] == "dijkstra"

# Negative edge, no cycle: auto picks Bellman-Ford.
# 1->2 (2), 2->3 (-1), 1->3 (5): dist = [0 2 1], path [1 2 3].
W = "[0 2 5; inf 0 -1; inf inf 0]"
e = env(f"[dist, path, pred, info] = shortestpath({W}, 1, 3);"
        "meth = info.method;")
assert e["dist"].tolist() == [[0.0, 2.0, 1.0]]
assert e["path"].tolist() == [[1.0, 2.0, 3.0]]
assert e["meth"] == "bellman"

# Zero-weight arc is a real arc (Inf means no arc).
e = env("[dist, path] = shortestpath([0 0 5; inf 0 1; inf inf 0], 1, 3);")
assert e["dist"].tolist() == [[0.0, 0.0, 1.0]]
assert e["path"].tolist() == [[1.0, 2.0, 3.0]]

# Unreachable target: Inf distance, empty path; method-only call form.
e = env("[dist, path] = shortestpath([0 1 inf; inf 0 inf; inf inf 0], 1, 3);")
assert e["dist"].tolist()[0][2] == float("inf")
assert e["path"].size == 0
e = env("[dist, path, pred, info] = "
        "shortestpath([0 2 5; inf 0 -1; inf inf 0], 1, [], 'bellman');")
assert e["dist"].tolist() == [[0.0, 2.0, 1.0]]
assert e["path"].size == 0

# Errors: Dijkstra forced on negative weights, reachable negative cycle,
# NaN weight, unknown method.
expect_error("shortestpath([0 -1; inf 0], 1, 2, 'dijkstra');")
expect_error("shortestpath([0 1 inf; inf 0 -2; inf 1 0], 1, 3);")
expect_error("shortestpath([0 nan; inf 0], 1, 2);")
expect_error("shortestpath([0 1; inf 0], 1, 2, 'floyd');")

print("test_ext_phase255: OK")
