"""Phase 257 tests: hungarian2 forbidden + rectangular assignment."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Rectangular 2x3 with a forbidden cell: row1->2 (2), row2->3 (3), total 5.
e = env("[pairs, total, assign, info] = hungarian2([9 2 inf; 6 4 3]);"
        "nf = info.nForbidden;")
assert e["pairs"].tolist() == [[1.0, 2.0], [2.0, 3.0]]
assert e["total"].tolist() == [[5.0]]
assert e["assign"].tolist() == [[2.0, 3.0]]
assert e["nf"].tolist() == [[1.0]]

# Square classic: [9 2 7; 6 4 3; 5 8 1] -> 1->2, 2->1... check by hand:
# permutations: 123:9+4+1=14, 132:9+3+8=20, 213:2+6+1=9, 231:2+3+5=10,
# 312:7+6+8=21, 321:7+4+5=16. Optimum 9 with pairs (1,2),(2,1),(3,3).
e = env("[pairs, total, assign] = hungarian2([9 2 7; 6 4 3; 5 8 1]);")
assert e["total"].tolist() == [[9.0]]
assert e["assign"].tolist() == [[2.0, 1.0, 3.0]]

# Tall rectangle 3x2: only 2 rows assigned, one assign entry is 0.
# Costs: best is row1->1 (1), row2->2 (1), total 2, row3 unassigned.
e = env("[pairs, total, assign] = hungarian2([1 9; 9 1; 5 5]);")
assert e["total"].tolist() == [[2.0]]
assert e["assign"].tolist() == [[1.0, 2.0, 0.0]]
assert len(e["pairs"].tolist()) == 2

# Maximization with a forbidden (-Inf) cell:
# profit [5 -inf; 1 4] -> 1->1, 2->2, total 9.
e = env("[pairs, total, assign] = hungarian2([5 -inf; 1 4], 'max');")
assert e["total"].tolist() == [[9.0]]
assert e["assign"].tolist() == [[1.0, 2.0]]

# Negative costs are fine when minimizing.
e = env("[pairs, total] = hungarian2([-5 1; 1 -5]);")
assert e["total"].tolist() == [[-10.0]]

# Errors: infeasible forbidden pattern, NaN, wrong Inf sign for the mode.
expect_error("hungarian2([inf inf; 1 2]);")
expect_error("hungarian2([1 nan; 3 4]);")
expect_error("hungarian2([1 inf; 3 4], 'max');")
expect_error("hungarian2([1 -inf; 3 4]);")

print("test_ext_phase257: OK")
