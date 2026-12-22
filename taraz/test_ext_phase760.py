#!/usr/bin/env python3
"""Phase 760 tests: cachepolicy. Classic hand-computed traces."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Belady's classic trace, capacity 3: FIFO 9 misses, LRU 10,
# OPT 7 (hand-derived); capacity 4 FIFO worsens to 10 (anomaly).
trace = "[1 2 3 4 1 2 5 1 2 3 4 5]"
src = f"out = cachepolicy({trace}, 3, 'all'); "
misses = dict(zip(
    run_source(src).env["out"].data[0][0]["policies"].data[0],
    list(val(src + "x = out.misses;")[0])))
assert misses["fifo"] == 9, misses
assert misses["lru"] == 10, misses
assert misses["opt"] == 7, misses
assert misses["opt"] == min(misses.values())
assert val(src + "x = out.bestPolicy;") == "opt"
src4 = f"out = cachepolicy({trace}, 4, 'fifo'); "
assert val(src4 + "x = out.misses;")[0, 0] == 10  # Belady anomaly
# LRU order: 1 2 3 (misses), 1 hit -> order 2,3,1; 4 miss evicts 2.
src2 = "out = cachepolicy([1 2 3 1 4], 3, 'lru'); "
assert val(src2 + "x = out.hits;")[0, 0] == 1
assert list(val(src2 + "x = out.evictions;")[0]) == [2]
assert list(val(src2 + "x = out.finalCache;")[0]) == [3, 1, 4]
# FIFO ignores the hit: 4 evicts 1.
src3 = "out = cachepolicy([1 2 3 1 4], 3, 'fifo'); "
assert list(val(src3 + "x = out.evictions;")[0]) == [1]
# LFU: 1 used 3x, 2 used 2x, 3 used 1x; inserting 4 evicts 3.
src5 = "out = cachepolicy([1 1 1 2 2 3 4], 3, 'lfu'); "
assert list(val(src5 + "x = out.evictions;")[0]) == [3]
assert val(src5 + "x = out.hits;")[0, 0] == 3
# CLOCK second chance: 1 2 3 fill, 1 hit sets its bit; 4 sweeps
# clearing bits and evicts 1 (hand starts at slot of 1 after fill).
src6 = "out = cachepolicy([1 2 3 1 4 2], 3, 'clock'); "
assert val(src6 + "x = out.hits;")[0, 0] == 2
# Hit rate arithmetic.
src7 = "out = cachepolicy([1 1 1 1], 2, 'lru'); "
assert val(src7 + "x = out.hitRate;")[0, 0] == 0.75
assert val(src7 + "x = out.evictionCount;")[0, 0] == 0
expect_error("out = cachepolicy([1 2], 0, 'lru');")
expect_error("out = cachepolicy([1 2], 2, 'random');")
expect_error("out = cachepolicy([1.5 2], 2, 'lru');")
print("phase 760 cachepolicy: all tests passed")
