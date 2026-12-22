"""Phase 258 tests: binpack first-fit decreasing."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Sizes .6 .6 .5 .5 .4 .4, capacity 1: FFD packs [.6,.4] [.6,.4] [.5,.5]
# -> 3 bins, all loads 1, lower bound ceil(3/1)=3 (optimal).
src = ("[bins, nbins, loads, assign, info] = "
       "binpack([0.6 0.6 0.5 0.5 0.4 0.4], 1);"
       "b1 = bins{1}; b3 = bins{3}; lb = info.lowerBound;"
       "util = info.utilization;")
e = env(src)
assert e["nbins"].tolist() == [[3.0]]
assert e["loads"].tolist() == [[1.0, 1.0, 1.0]]
assert e["b1"].tolist() == [[1.0, 5.0]]
assert e["b3"].tolist() == [[3.0, 4.0]]
assert e["assign"].tolist() == [[1.0, 2.0, 3.0, 3.0, 1.0, 2.0]]
assert e["lb"].tolist() == [[3.0]]
assert abs(e["util"].tolist()[0][0] - 1.0) < 1e-12

# Default capacity 1; unsorted input is packed largest-first but assign
# still refers to original item numbers: sizes [.2 .9 .2] -> bin1 [.9],
# bin2 [.2,.2].
src = "[bins, nbins, loads, assign] = binpack([0.2 0.9 0.2]);"
e = env(src)
assert e["nbins"].tolist() == [[2.0]]
assert e["assign"].tolist() == [[2.0, 1.0, 2.0]]
assert abs(e["loads"].tolist()[0][1] - 0.4) < 1e-12

# Capacity other than 1: sizes [6 6 5 5], capacity 10 -> [6] [6] [5,5]:
# 3 bins; lower bound max(ceil(22/10), two items > 5) = 3.
src = "[bins, nbins, loads, assign, info] = binpack([6 6 5 5], 10);"
e = env(src)
assert e["nbins"].tolist() == [[3.0]]
assert e["loads"].tolist() == [[6.0, 6.0, 10.0]]

# Single item exactly filling a bin.
e = env("[bins, nbins] = binpack([1], 1);")
assert e["nbins"].tolist() == [[1.0]]

# Errors: item larger than capacity, non-positive size, bad capacity.
expect_error("binpack([0.5 1.5], 1);")
expect_error("binpack([0.5 0], 1);")
expect_error("binpack([0.5], 0);")
expect_error("binpack([], 1);")

print("test_ext_phase258: OK")
