#!/usr/bin/env python3
"""Phase 653 tests: shamir. All k-subsets reconstruct; k-1 do not."""
import itertools

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# GF(256) sanity through a hand-checkable split: secret 'A' (0x41),
# k=2, seeded.  Instead of depending on the RNG stream, verify the
# algebra independently: take two shares, interpolate in Python with
# an independent GF implementation, expect 0x41.
def gf_mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else a << 1
        b >>= 1
    return r


def gf_inv(a):
    return next(i for i in range(1, 256) if gf_mul(a, i) == 1)


src = "shares = shamir('split', 'A', 2, 4, 7); "
raw = [bytes.fromhex(val(src + f"x = shares{{{i}}};"))
       for i in range(1, 5)]
assert [r[0] for r in raw] == [1, 2, 3, 4]
for (x1, y1), (x2, y2) in itertools.combinations(
        [(r[0], r[1]) for r in raw], 2):
    # f(0) = y1*x2/(x1^x2) ^ y2*x1/(x1^x2) in GF(256)
    den = gf_inv(x1 ^ x2)
    secret = gf_mul(y1, gf_mul(x2, den)) ^ gf_mul(y2, gf_mul(x1, den))
    assert secret == 0x41

# 3-of-5: every 3-subset reconstructs the Persian secret.
secret = "راز-تراز"
src = f"shares = shamir('split', '{secret}', 3, 5, 42); "
for combo in itertools.combinations(range(1, 6), 3):
    cell = "{" + ", ".join(f"shares{{{i}}}" for i in combo) + "}"
    assert val(src + f"x = shamir('combine', {cell});") == secret, combo
# More than k shares also reconstruct.
assert val(src + "x = shamir('combine', shares);") == secret
# k-1 = 2 shares must not yield the secret (wrong bytes or error).
try:
    got = val(src + "x = shamir('combine', {shares{1}, shares{2}});")
    assert got != secret
except EvalError:
    pass
# Share format: 1 + len(secret bytes) bytes as hex.
share1 = val(src + "x = shares{1};")
assert len(share1) == 2 * (1 + len(secret.encode("utf-8")))
# Duplicate share rejected; k > n rejected.
expect_error(src + "x = shamir('combine', {shares{1}, shares{1}, "
             "shares{2}});")
expect_error("x = shamir('split', 's', 4, 3);")
expect_error("x = shamir('split', '', 2, 3);")
expect_error("x = shamir('combine', {'zz', '0102'});")
print("phase 653 shamir: all tests passed")
