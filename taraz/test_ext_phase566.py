#!/usr/bin/env python3
"""Phase 566 tests: bom2. Hand-exploded product tree."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# A uses 2 B and 3 C; B uses 4 C. Demand 10 A:
# gross A=10, B=20, C=10*3 + 20*4 = 110.
# Own costs [5 2 1]: rolled C=1, B=2+4=6, A=5+12+3=20; total 200.
# Leads [1 2 3]: cumulative C=3, B=5, A=1+max(5,3)=6.
src = ("[gross, info] = bom2([0 2 3; 0 0 4; 0 0 0], 'Demand', [10 0 0], "
       "'UnitCost', [5 2 1], 'LeadTime', [1 2 3]); ")
assert np.allclose(val(src + "x = gross;", "x").ravel(), [10, 20, 110])
assert np.allclose(val(src + "x = info.rolledCost;", "x").ravel(), [20, 6, 1])
assert abs(float(val(src + "x = info.totalCost;", "x")[0, 0]) - 200) < 1e-9
assert np.allclose(val(src + "x = info.lowLevel;", "x").ravel(), [1, 2, 3])
assert np.allclose(val(src + "x = info.cumulativeLeadTime;", "x").ravel(),
                   [6, 5, 3])
# C is used by A and B; B only by A; A by nobody.
assert np.allclose(val(src + "x = info.parentCount;", "x").ravel(), [0, 1, 2])
wu = val(src + "x = info.whereUsed;", "x")
assert np.allclose(wu[2], [1, 1, 0])
# Indented tree: A, B, C(under B), C(under A) with cumulative qtys
# 10, 20, 80, 30.
tree = val(src + "x = info.tree;", "x")
assert tree.shape == (4, 5)
assert list(tree[:, 0]) == [1, 2, 3, 3]
assert np.allclose(tree[:, 4], [10, 20, 80, 30])

# Default demand: one unit of the end item A -> gross [1 2 11].
src = "[gross, info] = bom2([0 2 3; 0 0 4; 0 0 0]); "
assert np.allclose(val(src + "x = gross;", "x").ravel(), [1, 2, 11])

# Scrap: B scraps 50%, so 10 A needing 2 B each requires 40 B gross.
src = ("[gross, info] = bom2([0 2; 0 0], 'Demand', [10 0], "
       "'Scrap', [0 0.5]); ")
assert np.allclose(val(src + "x = gross;", "x").ravel(), [10, 40])

# Common part across two end items: A->2C, B->3C, demand [10 10]
# -> C gross 20+30=50.
src = ("[gross, info] = bom2([0 0 2; 0 0 3; 0 0 0], "
       "'Demand', [10 10 0]); ")
assert np.allclose(val(src + "x = gross;", "x").ravel(), [10, 10, 50])

expect_error("[g, i] = bom2([0 1; 1 0]);")                    # cycle
expect_error("[g, i] = bom2([1 0; 0 0]);")                    # diagonal
expect_error("[g, i] = bom2([0 1 2; 0 0 1]);")                # not square
expect_error("[g, i] = bom2([0 1; 0 0], 'Scrap', [0 1]);")
print("phase 566 bom2: all tests passed")
