#!/usr/bin/env python3
"""Phase 524 tests: splitplot. Hand-computed / reference values."""
import math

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

# Design mode: 2x3x4=24 runs, each block holds both A levels with
# all B levels inside each whole plot.
src = "[layout, info] = splitplot(2, 3, 4, 'Seed', 1); "
assert num(src + "x = info.runs;") == 24
lay = val(src + "x = layout;", "x")
for blk in (1, 2, 3, 4):
    rows = [r for r in lay if r[0] == blk]
    assert len(rows) == 6
    for av in (1, 2):
        assert sorted(r[2] for r in rows if r[1] == av) == [1, 2, 3]
# Analysis on constructed data: y=10+block+A+B+wp-noise+tiny noise,
# A in {-2,2}, B in {-1,0,1}. SS_B = r*a*sum(B^2)=12 exactly,
# B means 10.05/11.05/12.05, AB SS ~ 0, A tested on Error(a).
rows = []
wp = {(0, 0): 0.3, (0, 1): -0.2, (1, 0): -0.1,
      (1, 1): 0.4, (2, 0): 0.2, (2, 1): -0.3}
for blk in range(3):
    for ai, A in enumerate([-2, 2]):
        for bi, B in enumerate([-1, 0, 1]):
            y = 10 + blk + A + B + wp[(blk, ai)] \
                + 0.05 * ((blk + ai + bi) % 3 - 1)
            rows.append([blk + 1, ai + 1, bi + 1, y])
mat = ";".join(" ".join(str(v) for v in r) for r in rows)
srca = f"[tbl, info] = splitplot([{mat}]); "
assert abs(num(srca + "x = tbl(4,1);") - 12) < 1e-9
assert abs(num(srca + "x = tbl(5,1);")) < 1e-9
bm = val(srca + "x = info.bMeans;", "x")
assert all(abs(bm[0, j] - [10.05, 11.05, 12.05][j]) < 1e-9
           for j in range(3))
# df: Block2 A1 Ea2 B2 AB2 Eb8 total17.
dfs = [num(srca + f"x = tbl({i},2);") for i in range(1, 8)]
assert dfs == [2, 1, 2, 2, 2, 8, 17]
assert num(srca + "x = info.pB;") < 0.001
assert num(srca + "x = info.pAB;") > 0.99
# SS decomposition closes.
ss = [num(srca + f"x = tbl({i},1);") for i in range(1, 8)]
assert abs(sum(ss[:6]) - ss[6]) < 1e-8
expect_error("[t, i] = splitplot([1 1 1 5; 1 1 2 6]);")
expect_error("[t, i] = splitplot(1, 3, 4);")
print("phase 524 splitplot: all tests passed")
