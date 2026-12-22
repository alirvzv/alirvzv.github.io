"""Phase 251 tests: knap01 exact 0/1 knapsack."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def val(src, name):
    return env(src)[name].tolist()


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Hand case: capacity 5, items 1+2 (w 2+3, v 3+4) beat item 4 alone (v 6).
src = "[best, items, weight, x] = knap01([2 3 4 5], [3 4 5 6], 5);"
assert val(src, "best") == [[7.0]]
assert val(src, "items") == [[1.0, 2.0]]
assert val(src, "weight") == [[5.0]]
assert val(src, "x") == [[1.0, 1.0, 0.0, 0.0]]

# Classic textbook case: w=[1 3 4 5], v=[1 4 5 7], cap=7 -> items 2+3, v=9.
src = "[best, items, weight] = knap01([1 3 4 5], [1 4 5 7], 7);"
assert val(src, "best") == [[9.0]]
assert val(src, "items") == [[2.0, 3.0]]
assert val(src, "weight") == [[7.0]]

# Zero-weight positive item is always taken; negative value never is.
src = "[best, items, weight, x] = knap01([0 2 1], [5 3 -4], 2);"
assert val(src, "best") == [[8.0]]
assert val(src, "items") == [[1.0, 2.0]]
assert val(src, "x") == [[1.0, 1.0, 0.0]]

# Nothing fits: best 0, empty items.
e = env("[best, items, weight] = knap01([5 6], [10 10], 3);")
assert e["best"].tolist() == [[0.0]]
assert e["items"].size == 0
assert e["weight"].tolist() == [[0.0]]

# Column vectors work too; single output is best.
assert val("b = knap01([2; 3], [3; 4], 3);", "b") == [[4.0]]

# Errors: fractional weight, negative weight, length mismatch, bad arity.
expect_error("knap01([1.5 2], [3 4], 3);")
expect_error("knap01([-1 2], [3 4], 3);")
expect_error("knap01([1 2], [3], 3);")
expect_error("knap01([1 2], [3 4]);")

print("test_ext_phase251: OK")
