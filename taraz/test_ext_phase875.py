#!/usr/bin/env python3
"""Phase 875 tests: blockmatmul.  [1 2;3 4]*[5 6;7 8] =
[19 22; 43 50] by hand; block=1 gives 8 block multiplies and
traffic 8 blocks * (1+1) elements * 8 bytes = 128, equal to
the naive model 2*2*2*2*8 = 128 (no reuse at block 1)."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["C"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


C, info = run("[C, info] = blockmatmul([1 2; 3 4], [5 6; 7 8], 1);")
assert [[float(v) for v in r] for r in C] == [[19, 22], [43, 50]]
assert field(info, "flops") == 16
assert field(info, "nBlocks") == 8
assert field(info, "trafficBytes") == 128
assert field(info, "naiveTrafficBytes") == 128
assert field(info, "trafficRatio") == 1
# Rectangular: 2x3 by 3x2, hand product [[58 64]; [139 154]].
C, info = run("[C, info] = blockmatmul([1 2 3; 4 5 6], "
              "[7 8; 9 10; 11 12], 2);")
assert [[float(v) for v in r] for r in C] == [[58, 64], [139, 154]]
assert field(info, "m") == 2
assert field(info, "k") == 3
assert field(info, "n") == 2
# Larger block than matrix: single block, traffic below naive.
C, info = run("[C, info] = blockmatmul(eye(4), [1 2 3 4; 5 6 7 8; "
              "9 10 11 12; 13 14 15 16], 32);")
assert float(C[2, 3]) == 12
assert field(info, "nBlocks") == 1
assert field(info, "trafficBytes") == (16 + 16) * 8
assert field(info, "trafficRatio") > 1
assert field(info, "fitsL1") == 1
# Huge block does not fit L1: 3*128^2*8 = 393216 > 32768.
C, info = run("[C, info] = blockmatmul([2], [3], 128);")
assert float(C[0, 0]) == 6
assert field(info, "tileBytes") == 3 * 128 * 128 * 8
assert field(info, "fitsL1") == 0
assert field(info, "fitsL2") == 0
expect_error("[C, info] = blockmatmul([1 2], [1 2]);")
expect_error("[C, info] = blockmatmul([1], [1], 0);")
print("phase 875 blockmatmul: all tests passed")
