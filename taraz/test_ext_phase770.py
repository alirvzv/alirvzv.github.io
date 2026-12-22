#!/usr/bin/env python3
"""Phase 770 tests: hammingcode + reedsolomon.

Hamming expected words are hand-computed; Reed-Solomon expected
codewords come from an independent prototype implementation of
the same specification (GF tables, generator roots alpha^1..).
"""
from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [int(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Hamming (7,4), data 1011 at positions 3,5,6,7: parity bits
# p1 = 1^0^1 = 0, p2 = 1^1^1 = 1, p4 = 0^1^1 = 0, so the code
# word is 0 1 1 0 0 1 1 (the textbook example).
code, info = run("[code, info] = hammingcode([1 0 1 1]);", "code")
assert row(code) == [0, 1, 1, 0, 0, 1, 1]
assert field(info, "n") == 7
assert field(info, "k") == 4
assert field(info, "minDistance") == 3
assert row(info["parityPositions"]) == [1, 2, 4]
# Clean decode returns the data with zero syndrome.
data, info = run(
    "[data, info] = hammingcode([0 1 1 0 0 1 1], 'decode');",
    "data")
assert row(data) == [1, 0, 1, 1]
assert field(info, "errorPosition") == 0
assert row(info["syndrome"]) == [0, 0, 0]
# Flip position 5: syndrome is 101 binary = 5, correction exact.
data, info = run(
    "[data, info] = hammingcode([0 1 1 0 1 1 1], 'decode');",
    "data")
assert row(data) == [1, 0, 1, 1]
assert field(info, "errorPosition") == 5
assert row(info["syndrome"]) == [1, 0, 1]
assert row(info["correctedCode"]) == [0, 1, 1, 0, 0, 1, 1]
# Every single-bit flip of the (7,4) word is corrected.
base = [0, 1, 1, 0, 0, 1, 1]
for pos in range(7):
    bad = list(base)
    bad[pos] ^= 1
    vec = "[" + " ".join(map(str, bad)) + "]"
    data, info = run(
        f"[data, info] = hammingcode({vec}, 'decode');", "data")
    assert row(data) == [1, 0, 1, 1], pos
    assert field(info, "errorPosition") == pos + 1, pos
# Hamming (3,1) repetition code and (15,11) with r = 4.
code, info = run("[code, info] = hammingcode([1], 2);", "code")
assert row(code) == [1, 1, 1]
data11 = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
vec = "[" + " ".join(map(str, data11)) + "]"
code, info = run(f"[code, info] = hammingcode({vec}, 4);", "code")
assert field(info, "n") == 15
bad = row(code)
bad[12] ^= 1
vec = "[" + " ".join(map(str, bad)) + "]"
data, info = run(
    f"[data, info] = hammingcode({vec}, 'decode', 4);", "data")
assert row(data) == data11
assert field(info, "errorPosition") == 13
# Reed-Solomon GF(16), message 1..11, nsym = 4: parity from the
# independent prototype is [11 10 14 6], generator [1 13 12 8 7].
code, info = run(
    "[code, info] = reedsolomon([1 2 3 4 5 6 7 8 9 10 11], 4, 4);",
    "code")
assert row(code) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                     11, 10, 14, 6]
assert row(info["generator"]) == [1, 13, 12, 8, 7]
assert field(info, "minDistance") == 5
# Two symbol errors (the correction limit) are repaired.
bad = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 10, 14, 6]
bad[0] ^= 9
bad[13] ^= 3
vec = "[" + " ".join(map(str, bad)) + "]"
data, info = run(
    f"[data, info] = reedsolomon({vec}, 4, 'decode', 4);", "data")
assert row(data) == list(range(1, 12))
assert field(info, "errorsCorrected") == 2
# Reed-Solomon GF(256), "hello taraz" bytes, nsym = 10: parity
# from the independent prototype.
msg = [104, 101, 108, 108, 111, 32, 116, 97, 114, 97, 122]
parity = [181, 189, 96, 219, 252, 198, 241, 111, 201, 16]
vec = "[" + " ".join(map(str, msg)) + "]"
code, info = run(f"[code, info] = reedsolomon({vec}, 10);", "code")
assert row(code) == msg + parity
assert field(info, "m") == 8
# Five symbol errors (the limit for nsym = 10) are repaired.
bad = msg + parity
for pos, delta in ((0, 55), (3, 200), (7, 1), (12, 99), (20, 17)):
    bad[pos] ^= delta
vec = "[" + " ".join(map(str, bad)) + "]"
data, info = run(
    f"[data, info] = reedsolomon({vec}, 10, 'decode');", "data")
assert row(data) == msg
assert field(info, "errorsCorrected") == 5
# A detected-uncorrectable pattern: 3 errors at positions
# 1, 6, 15 (1-based) of the GF(16) word, each XOR 5, has no
# error pattern within capacity matching its syndrome.
bad = [4, 2, 3, 4, 5, 3, 7, 8, 9, 10, 11, 11, 10, 14, 3]
vec = "[" + " ".join(map(str, bad)) + "]"
expect_error(f"[data, info] = reedsolomon({vec}, 4, 'decode', 4);")
expect_error("[code, info] = hammingcode([1 0 1]);")
expect_error("[code, info] = hammingcode([1 0 1 2]);")
expect_error("[data, info] = hammingcode([0 1 1], 'decode');")
expect_error("[code, info] = reedsolomon([1 2 300], 4);")
expect_error("[code, info] = reedsolomon([1 2 3], 0);")
expect_error("[code, info] = reedsolomon([1 2 3], 4, 5);")
expect_error("[code, info] = reedsolomon([1 2 16], 4, 4);")
print("phase 770 hammingcode+reedsolomon: all tests passed")
