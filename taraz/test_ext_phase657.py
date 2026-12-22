#!/usr/bin/env python3
"""Phase 657 tests: totp. RFC 4226 / RFC 6238 Appendix B vectors."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# RFC 6238 Appendix B, SHA-1, 8 digits, secret ASCII
# "12345678901234567890" (given via text: prefix).
secret = "text:12345678901234567890"
vectors = [(59, "94287082"), (1111111109, "07081804"),
           (1111111111, "14050471"), (1234567890, "89005924"),
           (2000000000, "69279037"), (20000000000, "65353130")]
for when, expected in vectors:
    got = val(f"x = totp('{secret}', {when}, 8);")
    assert got == expected, (when, got, expected)
# SHA-256 / SHA-512 rows of the same table (longer secrets).
s256 = "text:12345678901234567890123456789012"
s512 = "text:" + "1234567890" * 6 + "1234"  # 64-char RFC secret
assert val(f"x = totp('{s256}', 59, 8, 30, 'sha256');") == "46119246"
assert val(f"x = totp('{s512}', 59, 8, 30, 'sha512');") == "90693936"
# RFC 4226 Appendix D HOTP values, 6 digits.
hotp = ["755224", "287082", "359152", "969429", "338314",
        "254676", "287922", "162583", "399871", "520489"]
for counter, expected in enumerate(hotp):
    assert val(f"x = totp('hotp', '{secret}', {counter});") == expected
# Base32 secret equals its raw bytes: base32("12345678901234567890")
# = GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ.
b32 = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
assert val(f"x = totp('{b32}', 59, 8);") == "94287082"
# 6-digit truncation of the same step, leading zeros kept as text.
code6 = val(f"x = totp('{secret}', 1111111109, 6);")
assert code6 == "708180" or code6 == "07081804"[-6:]
# Verify: exact step, window tolerance, rejection outside window.
assert bool(val(f"x = totp('verify', '94287082', '{secret}', 59, 0, "
                "8);")[0, 0]) is True
assert bool(val(f"x = totp('verify', '94287082', '{secret}', 89, 1, "
                "8);")[0, 0]) is True   # next step, window 1
assert bool(val(f"x = totp('verify', '94287082', '{secret}', 89, 0, "
                "8);")[0, 0]) is False
assert bool(val(f"x = totp('verify', '00000000', '{secret}', 59, 1, "
                "8);")[0, 0]) is False
expect_error("x = totp('not!base32', 59);")
expect_error(f"x = totp('{secret}', 59, 7);")       # digits not 6/8
expect_error(f"x = totp('{secret}', -5);")
expect_error(f"x = totp('{secret}', 59, 8, 30, 'md5');")
print("phase 657 totp: all tests passed")
