#!/usr/bin/env python3
"""Phase 651 tests: hashchain. Independent hashlib recomputation."""
import hashlib

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Independent chain: h0 = SHA256(seed), tip = h5.
seed = b"my-secret-seed"
h = [hashlib.sha256(seed).digest()]
for _ in range(5):
    h.append(hashlib.sha256(h[-1]).digest())
src = "chain = hashchain('create', 'my-secret-seed', 5); "
assert val(src + "x = chain.tip;") == h[5].hex()
assert float(val(src + "x = chain.length;")[0, 0]) == 5
# Reveal order is h4, h3, h2, h1, h0.
for i in range(5):
    assert val(src + f"x = chain.reveals{{{i + 1}}};") == h[4 - i].hex()
# Each reveal hashes to the previously accepted value.
assert bool(val(src + "x = hashchain('next', chain.reveals{1}, "
                "chain.tip);")[0, 0]) is True
assert bool(val(src + "x = hashchain('next', chain.reveals{2}, "
                "chain.reveals{1});")[0, 0]) is True
# Skipping one reveal fails the one-step check...
assert bool(val(src + "x = hashchain('next', chain.reveals{2}, "
                "chain.tip);")[0, 0]) is False
# ...but verify with the right step count succeeds.
assert bool(val(src + "x = hashchain('verify', chain.reveals{3}, "
                "chain.tip, 3);")[0, 0]) is True
assert bool(val(src + "x = hashchain('verify', chain.reveals{3}, "
                "chain.tip, 2);")[0, 0]) is False
# Wrong seed -> different tip; hex seed equals raw bytes.
assert val("c = hashchain('create', 'other-seed', 5); x = c.tip;") \
    != h[5].hex()
hexseed = "hex:" + seed.hex()
assert val(f"c = hashchain('create', '{hexseed}', 5); x = c.tip;") \
    == h[5].hex()
expect_error("x = hashchain('create', 's', 0);")
expect_error("x = hashchain('create', '', 5);")
expect_error("x = hashchain('verify', 'abcd', '" + h[5].hex() + "', 1);")
expect_error("x = hashchain('nope', 's', 5);")
print("phase 651 hashchain: all tests passed")
