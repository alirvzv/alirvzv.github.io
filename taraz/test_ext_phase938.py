#!/usr/bin/env python3
"""Phase 938 tests: invinfer.  Relations are hand-known and
rechecked independently against the data."""
import math

from mr import run_source, EvalError

X = [[1, 2, 9], [2, 4, 8], [3, 6, 7], [4, 8, 6]]


def run(src):
    env = run_source(src).env
    return list(env["inv"].data[0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# x2 = 2*x1 and x1 + x3 = 10: two independent linear relations.
inv, info = run("[inv, info] = invinfer([1 2 9; 2 4 8; "
                "3 6 7; 4 8 6]);")
assert "x1 < x2" in inv
assert "x1 + x3 == 10" in inv
assert "1 <= x1 <= 4" in inv
assert "mod(x2, 2) == 0" in inv
assert field(info, "nInvariants") == len(inv)
assert [float(v) for v in info["lower"][0]] == [1, 2, 6]
assert [float(v) for v in info["upper"][0]] == [4, 8, 9]
assert all(math.isnan(float(v))
           for v in info["constants"][0])
relations = [[float(v) for v in row]
             for row in info["linearRelations"]]
assert len(relations) == 2, relations
# Independent recheck: every relation holds on every row, and
# the relation space contains both hand-known relations (the
# 2x4 relation matrix has rank 2 and annihilates them).
for coef in relations:
    for row in X:
        value = sum(coef[j] * row[j] for j in range(3)) \
            + coef[3]
        assert abs(value) < 1e-9, (coef, row)
for known in ([2, -1, 0, 0], [1, 0, 1, -10]):
    # known must be orthogonal to the null space complement:
    # projecting known onto relations spans it exactly when the
    # residual after least squares is zero.
    import numpy as np
    rel = np.array(relations)
    sol, *_ = np.linalg.lstsq(rel.T, np.array(known, float),
                              rcond=None)
    assert np.max(np.abs(rel.T @ sol - known)) < 1e-9
assert max(float(v)
           for v in info["relationResiduals"].ravel()) < 1e-9

# Constant column and modular residue.
inv, info = run(
    "[inv, info] = invinfer([2 7; 5 7; 8 7; 11 7], "
    "'Names', {'a', 'b'});")
assert "b == 7" in inv
assert "mod(a, 3) == 2" in inv
assert float(info["constants"][0, 1]) == 7
assert math.isnan(float(info["constants"][0, 0]))

# Small value set.
inv, info = run(
    "[inv, info] = invinfer([1; 2; 1; 2; 1; 2]);")
assert "x1 in {1, 2}" in inv

# Holdout validation exposes overfitted bounds but keeps the
# true relation x2 = 2*x1.
inv, info = run(
    "[inv, info] = invinfer([(1:10)', 2*(1:10)'], "
    "'Validate', 0.5);")
validated = [float(v) for v in info["validated"][0]]
assert field(info, "holdout") == 5
by_text = dict(zip(inv, validated))
assert by_text["1 <= x1 <= 5"] == 0
assert by_text["x1 > 0"] == 1
assert by_text["x1 < x2"] == 1
relation_texts = [t for t in inv if t.endswith("== 0")]
assert relation_texts
assert all(by_text[t] == 1 for t in relation_texts)
assert field(info, "nValidated") == sum(validated)
assert field(info, "nValidated") < len(inv)

expect_error("[inv, info] = invinfer([1 2]);")
expect_error(
    "[inv, info] = invinfer([1 2; 3 4], 'Names', {'a'});")
expect_error(
    "[inv, info] = invinfer([1; 2], 'Validate', 1.5);")
expect_error("[inv, info] = invinfer([1; NaN]);")
print("phase 938 invinfer: all tests passed")
