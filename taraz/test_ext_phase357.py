#!/usr/bin/env python3
"""Phase 357 tests: cvpartition."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Stratified 4-fold: class counts 10 and 6 -> fold test sizes
# 5,5,3,3 and every observation tested exactly once.
y = np.array([1] * 10 + [2] * 6)
yrows = "; ".join(str(int(v)) for v in y)
src = f"c = cvpartition([{yrows}], 'KFold', 4, 'Seed', 3); "
assert num(src + "x = c.NumTestSets;") == 4
sizes = sorted(val(src + "x = c.TestSize;", "x").ravel().tolist())
assert sizes == [3.0, 3.0, 5.0, 5.0], sizes
seen = np.zeros(16, dtype=int)
for fold in range(1, 5):
    mask = val(src + f"x = cvTest(c, {fold});", "x").ravel()
    train = val(src + f"x = cvTraining(c, {fold});", "x").ravel()
    assert not np.any(mask & train)
    assert np.all(mask | train)
    # Stratification: both classes in every fold.
    assert set(y[mask].tolist()) == {1, 2}
    seen += mask.astype(int)
assert np.all(seen == 1)
# Seed reproducibility.
t1 = val(src + "x = c.TestIndices{1};", "x")
t2 = val(src + "x = c.TestIndices{1};", "x")
assert np.array_equal(t1, t2)
# Holdout stratified: 30% of 10 and 10 -> 3 + 3 = 6 test.
srch = ("c = cvpartition([1;1;1;1;1;1;1;1;1;1;"
        "2;2;2;2;2;2;2;2;2;2], 'HoldOut', 0.3, 'Seed', 0); ")
assert num(srch + "x = c.TestSize;") == 6
mask = val(srch + "x = cvTest(c);", "x").ravel()
assert np.sum(mask[:10]) == 3 and np.sum(mask[10:]) == 3
# Leave-one-out.
srcl = "c = cvpartition(5, 'Leaveout'); "
assert num(srcl + "x = c.NumTestSets;") == 5
assert num(srcl + "x = c.TestSize(3);") == 1
assert num(srcl + "x = c.TrainSize(3);") == 4
# Unstratified by count only.
srcn = "c = cvpartition(10, 'KFold', 5, 'Seed', 1); "
assert sorted(val(srcn + "x = c.TestSize;", "x").ravel()
              .tolist()) == [2.0] * 5
expect_error("c = cvpartition([1;1;2;2], 'KFold', 5);")
expect_error("c = cvpartition(10, 'HoldOut', 1.5);")
expect_error("c = cvpartition(10, 'KFold', 1);")
expect_error("c = cvpartition(10, 'Stratify', true);")
expect_error(src + "m = cvTest(c, 5);")
expect_error(src + "m = cvTest(c);")
print("phase 357 cvpartition: all tests passed")
