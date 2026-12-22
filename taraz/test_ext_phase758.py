#!/usr/bin/env python3
"""Phase 758 tests: btree. Independent sorted-set reference."""
import random

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Hand case, t=2: insert 10 20 5 6 12 30 7 17, delete 10.
src = "out = btree([10 20 5 6 12 30 7 17], 2, [6 99 17], [10]); "
assert list(val(src + "x = out.inorder;")[0]) == \
    [5, 6, 7, 12, 17, 20, 30]
assert list(val(src + "x = out.found;")[0]) == [True, False, True]
assert val(src + "x = out.inserted;")[0, 0] == 8
assert val(src + "x = out.deleted;")[0, 0] == 1
assert bool(val(src + "x = out.invariantsOk;")[0, 0]) is True
assert val(src + "x = out.keyCount;")[0, 0] == 7
# Duplicates are not inserted twice.
src2 = "out = btree([5 5 5 1], 2); "
assert list(val(src2 + "x = out.inorder;")[0]) == [1, 5]
assert val(src2 + "x = out.inserted;")[0, 0] == 2
# Randomised reference check: inorder equals the sorted set after
# deletions, invariants hold, height within B-tree bounds.
rng = random.Random(42)
keys = rng.sample(range(1, 500), 200)
deletions = rng.sample(keys, 80)
remaining = sorted(set(keys) - set(deletions))
for t in (2, 3, 5):
    ks = " ".join(map(str, keys))
    ds = " ".join(map(str, deletions))
    s = f"out = btree([{ks}], {t}, [], [{ds}]); "
    assert list(val(s + "x = out.inorder;")[0]) == remaining, t
    assert bool(val(s + "x = out.invariantsOk;")[0, 0]) is True, t
    height = val(s + "x = out.height;")[0, 0]
    # n=120 keys, min degree t: height <= log_t((n+1)/2)+1
    import math
    assert height <= math.log(121 / 2, t) + 1.01, (t, height)
# Delete everything: empty tree, still valid.
src3 = "out = btree([1 2 3 4 5], 2, [3], [1 2 3 4 5]); "
assert val(src3 + "x = out.keyCount;")[0, 0] == 0
assert list(val(src3 + "x = out.found;")[0]) == [False]
assert bool(val(src3 + "x = out.invariantsOk;")[0, 0]) is True
expect_error("out = btree([1 2], 1);")
expect_error("out = btree([], 2);")
print("phase 758 btree: all tests passed")
