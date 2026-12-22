#!/usr/bin/env python3
"""Phase 873 tests: chunkmap.  Hand values: chunks of [1..5]
by 2 are [1 2] [3 4] [5], sums 3, 7, 5; map by 10 preserves
orientation."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["Y"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


Y, info = run("[Y, info] = chunkmap(@(c) sum(c), [1 2 3 4 5], 2);")
assert [float(v) for v in Y[0]] == [3, 7, 5]
assert info["mode"] == "reduce"
assert field(info, "nChunks") == 3
assert field(info, "peakElements") == 2
assert field(info, "peakBytes") == 16
assert field(info, "elements") == 5
Y, info = run("[Y, info] = chunkmap(@(c) c*10, [1 2 3 4 5], 2);")
assert [float(v) for v in Y[0]] == [10, 20, 30, 40, 50]
assert info["mode"] == "map"
# Column orientation preserved in map mode.
Y, info = run("[Y, info] = chunkmap(@(c) c+1, [1; 2; 3], 2);")
assert Y.shape == (3, 1)
assert [float(v) for v in Y[:, 0]] == [2, 3, 4]
# Chunk larger than the vector: one chunk.
Y, info = run("[Y, info] = chunkmap(@(c) sum(c), [1 2 3], 100);")
assert float(Y[0, 0]) == 6
assert field(info, "nChunks") == 1
assert field(info, "peakElements") == 3
expect_error("[Y, info] = chunkmap(@(c) c, [1 2], 0);")
expect_error("[Y, info] = chunkmap(@(c) [c c], [1 2 3], 2);")
expect_error("[Y, info] = chunkmap(@(c) c, [1 2; 3 4], 2);")
print("phase 873 chunkmap: all tests passed")
