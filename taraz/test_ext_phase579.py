#!/usr/bin/env python3
"""Phase 579 tests: discretize2. Hand-computed edges and bins."""
import math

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


# Uniform [0,10] 5 bins edges 0,2,4,6,8,10; 0->1, 2->2, 9.9->5, 10->5.
src = "[b, e, info] = discretize2([0 2 9.9 10], 'uniform', 5); "
# note: data min/max are 0/10 so edges as above
assert list(val(src + "x = e;", "x").ravel()) == [0, 2, 4, 6, 8, 10]
assert list(val(src + "x = b;", "x").ravel()) == [1, 2, 5, 5]

# Quantile of 1..8 into 4: edges at 0/25/50/75/100 pct = 1,2.75,4.5,
# 6.25,8 -> each bin holds exactly 2 values.
src = "[b, e, info] = discretize2(1:8, 'quantile', 4); "
assert np.allclose(val(src + "x = e;", "x").ravel(),
                   [1, 2.75, 4.5, 6.25, 8])
assert list(val(src + "x = info.counts;", "x").ravel()) == [2, 2, 2, 2]
assert list(val(src + "x = b;", "x").ravel()) == [1, 1, 2, 2, 3, 3, 4, 4]

# Jenks k=2 on [1,2,3,100]: optimal split {1,2,3}|{100}, edge 51.5,
# withinSS = (1+0+1)=2.
src = "[b, e, info] = discretize2([1 2 3 100], 'jenks', 2); "
assert list(val(src + "x = e;", "x").ravel()) == [1, 51.5, 100]
assert list(val(src + "x = b;", "x").ravel()) == [1, 1, 1, 2]
assert float(val(src + "x = info.withinSS;", "x")[0, 0]) == 2

# Jenks k=3 on two tight clusters + outlier [1,2,50,51,100]:
# {1,2}|{50,51}|{100} withinSS = 0.5+0.5+0 = 1.
src = "[b, e, info] = discretize2([1 2 50 51 100], 'kmeans', 3); "
assert list(val(src + "x = b;", "x").ravel()) == [1, 1, 2, 2, 3]
assert abs(float(val(src + "x = info.withinSS;", "x")[0, 0]) - 1) < 1e-9

# Sturges n=8: ceil(log2 8)+1 = 4 bins. sqrt n=16: 4 bins.
src = "[b, e, info] = discretize2(1:8, 'sturges'); "
assert float(val(src + "x = info.binCount;", "x")[0, 0]) == 4
src = "[b, e, info] = discretize2(1:16, 'sqrt'); "
assert float(val(src + "x = info.binCount;", "x")[0, 0]) == 4

# FD on 1..100: IQR=49.5, width=2*49.5/100^(1/3)=21.33, range 99
# -> ceil(99/21.33)=5 bins.
src = "[b, e, info] = discretize2(1:100, 'fd'); "
assert float(val(src + "x = info.binCount;", "x")[0, 0]) == 5

# Scott on 1..100: sd=29.01, width=3.5*29.01/4.64=21.88 -> 5 bins.
src = "[b, e, info] = discretize2(1:100, 'scott'); "
assert float(val(src + "x = info.binCount;", "x")[0, 0]) == 5

# NaN stays NaN; constant data one bin.
src = "[b, e] = discretize2([1 NaN 3], 'uniform', 2); "
b = val(src + "x = b;", "x").ravel()
assert b[0] == 1 and math.isnan(b[1]) and b[2] == 2
src = "[b, e, info] = discretize2([7 7 7], 'quantile', 3); "
assert float(val(src + "x = info.binCount;", "x")[0, 0]) == 1
assert list(val(src + "x = b;", "x").ravel()) == [1, 1, 1]

# IncludedEdge right: edges [0,5,10], value 5 -> bin 1 (not 2).
src = ("[b, e] = discretize2([0 5 10], 'uniform', 2, "
       "'IncludedEdge', 'right'); ")
assert list(val(src + "x = b;", "x").ravel()) == [1, 1, 2]

expect_error("[b, e] = discretize2([1 2], 'bogus');")
expect_error("[b, e] = discretize2([1 2], 'fd', 3);")
expect_error("[b, e] = discretize2([NaN NaN], 'uniform', 2);")
print("phase 579 discretize2: all tests passed")
