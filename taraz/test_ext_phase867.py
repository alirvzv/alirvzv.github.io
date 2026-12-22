#!/usr/bin/env python3
"""Phase 867 tests: binpack2.  Hand-packed instances; the exact
optimum is also recomputed by brute force assignment search."""
import itertools
import random

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [float(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def audit(sizes, capacity, assign, nbins):
    assert len(set(assign)) == nbins
    loads = {}
    for s, b in zip(sizes, assign):
        loads[b] = loads.get(b, 0) + s
    assert all(v <= capacity + 1e-9 for v in loads.values())

# FFD/BFD both use 4 bins on [5 5 4 4 3 3 3 3] cap 10, but the
# optimum is 3 (5+5, 4+3+3, 4+3+3) and L1 = ceil(30/10) = 3
# already proves it.
nbins, info = run(
    "[nbins, info] = binpack2([5 5 4 4 3 3 3 3], 10);", "nbins")
assert float(nbins[0, 0]) == 3
assert field(info, "ffdBins") == 4
assert field(info, "bfdBins") == 4
assert field(info, "optimalBins") == 3
assert field(info, "lowerBoundL1") == 3
assert field(info, "lowerBound") == 3
audit([5, 5, 4, 4, 3, 3, 3, 3], 10,
      [int(v) for v in row(info["optimalAssign"])], 3)
audit([5, 5, 4, 4, 3, 3, 3, 3], 10,
      [int(v) for v in row(info["ffdAssign"])], 4)
# Perfect pack: [6 6 5 5 4 4] cap 10 -> 3 bins every way.
nbins, info = run(
    "[nbins, info] = binpack2([6 6 5 5 4 4], 10);", "nbins")
assert float(nbins[0, 0]) == 3
assert field(info, "ffdBins") == 3
assert field(info, "bfdBins") == 3
# L2 beats L1: three items of 6 and three of 5, cap 10.  Total
# 33 -> L1 = 4.  Big items (>5): three 6s, each alone, residual
# 4 each = 12; small total 15, excess 3 -> one more bin: L2 = 4.
# Optimum is 5?  6+? nothing fits with 6 except <=4: bins are
# 6,6,6,5+5,5 -> 5.  L2 = 4 <= 5 as a bound must be.
nbins, info = run(
    "[nbins, info] = binpack2([6 6 6 5 5 5], 10);", "nbins")
assert float(nbins[0, 0]) == 5
assert field(info, "lowerBoundL1") == 4
assert field(info, "lowerBoundL2") == 4
assert field(info, "optimalBins") == 5
# Default capacity 1.
nbins, info = run("[nbins, info] = binpack2([0.6 0.6 0.4 0.4]);",
                  "nbins")
assert float(nbins[0, 0]) == 2
assert field(info, "capacity") == 1
# Seeded instances vs brute-force optimum (try k = LB, LB+1, ...
# assignments into k bins by enumeration).
rng = random.Random(867)
for trial in range(5):
    n = 9
    sizes = [rng.randint(2, 9) for _ in range(n)]
    capacity = 12
    brute = None
    for k in range(1, n + 1):
        ok = False
        for choice in itertools.product(range(k), repeat=n):
            loads = [0] * k
            for s, b in zip(sizes, choice):
                loads[b] += s
            if all(v <= capacity for v in loads):
                ok = True
                break
        if ok:
            brute = k
            break
    src = ("[nbins, info] = binpack2(["
           + " ".join(map(str, sizes)) + "], 12);")
    nbins, info = run(src, "nbins")
    assert float(nbins[0, 0]) == brute, trial
    assert field(info, "lowerBound") <= brute
    assert field(info, "ffdBins") >= brute
    assert field(info, "bfdBins") >= brute
expect_error("[nbins, info] = binpack2([11 2], 10);")
expect_error("[nbins, info] = binpack2([0 2], 10);")
expect_error("[nbins, info] = binpack2([2 2], 0);")
print("phase 867 binpack2: all tests passed")
