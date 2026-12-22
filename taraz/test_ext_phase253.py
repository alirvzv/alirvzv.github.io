"""Phase 253 tests: graphcolor Welsh-Powell coloring."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Triangle 1-2-3 plus pendant 4 on 3. Degrees 2,2,3,1 -> order 3,1,2,4;
# colors: 3->1, 1->2, 2->3 (neighbors 1,3 colored 2,1), 4->2.
src = ("[colors, nc, order, classes] = "
       "graphcolor([0 1 1 0; 1 0 1 0; 1 1 0 1; 0 0 1 0]);"
       "c1 = classes{1}; c2 = classes{2};")
e = env(src)
assert e["colors"].tolist() == [[2.0, 3.0, 1.0, 2.0]]
assert e["nc"].tolist() == [[3.0]]
assert e["order"].tolist() == [[3.0, 1.0, 2.0, 4.0]]
assert e["c1"].tolist() == [[3.0]]
assert e["c2"].tolist() == [[1.0, 4.0]]

# Path 1-2-3-4 is bipartite: 2 colors, adjacent nodes differ.
src = "[colors, nc] = graphcolor([0 1 0 0; 1 0 1 0; 0 1 0 1; 0 0 1 0]);"
e = env(src)
cols = e["colors"].tolist()[0]
assert e["nc"].tolist() == [[2.0]]
assert cols[0] != cols[1] and cols[1] != cols[2] and cols[2] != cols[3]

# Complete graph K4 needs 4 colors; empty graph needs 1.
e = env("[colors, nc] = graphcolor(ones(4) - eye(4));")
assert e["nc"].tolist() == [[4.0]]
assert sorted(e["colors"].tolist()[0]) == [1.0, 2.0, 3.0, 4.0]
e = env("[colors, nc] = graphcolor(zeros(3));")
assert e["colors"].tolist() == [[1.0, 1.0, 1.0]]
assert e["nc"].tolist() == [[1.0]]

# Asymmetric adjacency still counts as an undirected edge.
e = env("[colors, nc] = graphcolor([0 1; 0 0]);")
assert e["nc"].tolist() == [[2.0]]

# Errors: self-loop, non-square, NaN.
expect_error("graphcolor([1 0; 0 0]);")
expect_error("graphcolor([0 1 0; 1 0 1]);")
expect_error("graphcolor([0 nan; nan 0]);")

print("test_ext_phase253: OK")
