"""Phase 194 tests: discretize + groupsummary, hand-computed."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


# [0,1)=1 [1,2)=2 [2,3]=3 (last edge included), outside -> NaN
e = env("b = discretize([0 0.5 1 1.5 2 3 3.5 -1 nan], [0 1 2 3]);")
got = e["b"][0]
assert list(got[:6]) == [1, 1, 2, 2, 3, 3]
assert np.isnan(got[6:]).all()

# IncludedEdge right: (0,1]=1 (1,2]=2 (2,3]=3, first edge -> 1
e = env("b = discretize([0 0.5 1 1.5 3], [0 1 2 3],"
        "'IncludedEdge', 'right');")
assert list(e["b"][0]) == [1, 1, 1, 2, 3]

# nbins: x in [0,10], 5 bins of width 2; 10 lands in bin 5
e = env("[b, edges] = discretize([0 1.9 2 9.9 10], 5);")
assert list(e["edges"][0]) == [0, 2, 4, 6, 8, 10]
assert list(e["b"][0]) == [1, 1, 2, 5, 5]

# matrix shape preserved; Inf -> NaN
e = env("b = discretize([0.5 1.5; inf 2.5], [0 1 2 3]);")
assert e["b"].shape == (2, 2)
assert e["b"][0, 0] == 1 and e["b"][0, 1] == 2
assert np.isnan(e["b"][1, 0]) and e["b"][1, 1] == 3

# groupsummary mean: group1 (10+20)/2=15, group2 (30+50)/2=40
e = env("[s, g, n] = groupsummary([1 1 2 2], [10 20 30 50], 'mean');")
assert np.allclose(e["s"].ravel(), [15, 40])
assert np.allclose(e["g"].ravel(), [1, 2])
assert np.allclose(e["n"].ravel(), [2, 2])

# default method is mean; unsorted groups come back sorted
e = env("[s, g] = groupsummary([2 1 2 1], [30 10 50 20]);")
assert np.allclose(e["s"].ravel(), [15, 40])
assert np.allclose(e["g"].ravel(), [1, 2])

# sum/min/max/median/std on group [2 4 4 4 5 5 7 9] (mean 5, sample
# std sqrt(32/7)) plus a singleton group
e = env("g = [1 1 1 1 1 1 1 1 2]; x = [2 4 4 4 5 5 7 9 100];"
        "su = groupsummary(g, x, 'sum');"
        "mn = groupsummary(g, x, 'min');"
        "mx = groupsummary(g, x, 'max');"
        "md = groupsummary(g, x, 'median');"
        "sd = groupsummary(g, x, 'std');"
        "ct = groupsummary(g, x, 'count');"
        "rg = groupsummary(g, x, 'range');")
assert np.allclose(e["su"].ravel(), [40, 100])
assert np.allclose(e["mn"].ravel(), [2, 100])
assert np.allclose(e["mx"].ravel(), [9, 100])
assert np.allclose(e["md"].ravel(), [4.5, 100])
assert abs(e["sd"][0, 0] - np.sqrt(32 / 7)) < 1e-12
assert e["sd"][1, 0] == 0
assert np.allclose(e["ct"].ravel(), [8, 1])
assert np.allclose(e["rg"].ravel(), [7, 0])

# two data columns at once; NaN ignored in the statistic
e = env("[s, g, n] = groupsummary([1;1;2], [10 nan; 20 4; 30 6],"
        "'mean');")
assert np.allclose(e["s"], [[15, 4], [30, 6]])

# text groups (cellstr), sorted alphabetically
e = env("[s, g, n] = groupsummary({'b','a','b','a'}, [1 10 3 20],"
        "'sum');")
assert np.allclose(e["s"].ravel(), [30, 4])
assert [row[0] for row in e["g"].data] == ["a", "b"]
assert np.allclose(e["n"].ravel(), [2, 2])

# two-key grouping: (1,1):10, (1,2):20+40, (2,1):30
e = env("[s, g, n] = groupsummary([1 1; 1 2; 2 1; 1 2],"
        "[10; 20; 30; 40], 'mean');")
assert np.allclose(e["g"], [[1, 1], [1, 2], [2, 1]])
assert np.allclose(e["s"].ravel(), [10, 30, 30])
assert np.allclose(e["n"].ravel(), [1, 2, 1])

errs = 0
for bad in ("b = discretize([1 2], [0 0 1]);",          # edges not incr
            "b = discretize([1 2], 0);",                # nbins < 1
            "b = discretize([1 2], [0 1], 'IncludedEdge', 'middle');",
            "[s, g] = groupsummary([1 1 2], [10 20], 'mean');",
            "[s, g] = groupsummary([1 2], [10 20], 'mode');"):
    try:
        run_source(bad)
    except EvalError:
        errs += 1
assert errs == 5, errs

print("phase194 discretize/groupsummary: all tests passed")
