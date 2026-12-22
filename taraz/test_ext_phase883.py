#!/usr/bin/env python3
"""Phase 883 tests: mempool.  Hand trace, capacity 100:
alloc 30 -> rounded 32 at 0; alloc 30 -> 32 at 32; free id 1;
alloc 20 -> rounded 24, first-fit at 0.  Peak 64, final used
56, free 44 in blocks [24,8) and [64,100): largest 36,
fragmentation 1-36/44, internal waste (24-20)+(32-30)=6."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["addrs"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


addrs, info = run("[addrs, info] = mempool([1 30; 1 30; -1 1; "
                  "1 20], 100);")
assert [float(v) for v in addrs[:, 0]] == [0, 32, 0, 0]
assert field(info, "peakUsed") == 64
assert field(info, "finalUsed") == 56
assert field(info, "freeBytes") == 44
assert field(info, "largestFree") == 36
assert abs(field(info, "fragmentation") - (1 - 36 / 44)) < 1e-12
assert field(info, "internalWaste") == 6
assert field(info, "allocs") == 3
assert field(info, "frees") == 1
assert field(info, "failures") == 0
assert field(info, "freeBlocks") == 2
# Coalescing: free both neighbours, one big block again.
addrs, info = run("[addrs, info] = mempool([1 40; 1 40; -1 1; "
                  "-1 2; 1 96], 100);")
assert [float(v) for v in addrs[:, 0]] == [0, 40, 0, 40, 0]
assert field(info, "freeBlocks") == 1
assert field(info, "largestFree") == 4
# Failure returns -1, does not raise.
addrs, info = run("[addrs, info] = mempool([1 64; 1 64], 100);")
assert [float(v) for v in addrs[:, 0]] == [0, -1]
assert field(info, "failures") == 1
assert field(info, "finalUsed") == 64
expect_error("[addrs, info] = mempool([1 8; -1 7], 100);")
expect_error("[addrs, info] = mempool([2 8], 100);")
expect_error("[addrs, info] = mempool([1 0], 100);")
print("phase 883 mempool: all tests passed")
