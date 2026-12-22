#!/usr/bin/env python3
"""Phase 203 tests: taguchi / snratio / taguchieffects."""
import math

import numpy as np

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


# L4 for three 2-level factors: balanced columns, all level pairs occur.
src = "[design, info] = taguchi([2 2 2]);"
design = val(src, "design")
assert design.shape == (4, 3)
for j in range(3):
    assert sorted(design[:, j].tolist()) == [1, 1, 2, 2]
for j in range(3):
    for k in range(j + 1, 3):
        pairs = sorted(zip(design[:, j].tolist(), design[:, k].tolist()))
        assert pairs == [(1, 1), (1, 2), (2, 1), (2, 2)]
info = val(src, "info").data[0][0]
assert info["array"] == "L4" and info["runs"][0, 0] == 4
assert info["dof"][0, 0] == 0

# Four 3-level factors fit L9; each level three times per column.
design = val("design = taguchi([3 3 3 3]);", "design")
assert design.shape == (9, 4)
for j in range(4):
    assert [int((design[:, j] == lev).sum()) for lev in (1, 2, 3)] \
        == [3, 3, 3]
# Explicit larger array is honoured.
assert val("design = taguchi([2 2], 8);", "design").shape == (8, 2)

# S/N hand values.
sn = val("sn = snratio([1 1; 2 2], 'smaller');", "sn")
assert np.allclose(sn.ravel(), [0, -10 * math.log10(4)], atol=1e-12)
sn = val("sn = snratio([1 1; 2 2], 'larger');", "sn")
assert np.allclose(sn.ravel(), [0, 10 * math.log10(4)], atol=1e-12)
# nominal: mean 3, var 2 => 10*log10(9/2).
sn = val("sn = snratio([2 4], 'nominal');", "sn")
assert abs(sn[0, 0] - 10 * math.log10(4.5)) < 1e-12

# Effects on the L4 first two columns with sn = [1;2;3;4]:
# factor 1 levels average (1,3) and (2,4); factor 2: (1,2) and (3,4).
src = "[effects, best] = taguchieffects(taguchi([2 2]), [1; 2; 3; 4]);"
assert np.allclose(val(src, "effects"), [[2, 3], [1.5, 3.5]])
assert np.allclose(val(src, "best"), [[2, 2]])

for bad in ("taguchi([2 3]);", "taguchi([2 2 2 2], 4);",
            "taguchi([4 4]);", "snratio([1 0], 'larger');",
            "snratio([2], 'nominal');", "snratio([1 1], 'bogus');",
            "taguchieffects([1 2; 2 1], [1; 2; 3]);"):
    try:
        run_source(bad)
        raise AssertionError(f"expected EvalError: {bad}")
    except EvalError:
        pass

print("test_ext_phase203: all passed")
