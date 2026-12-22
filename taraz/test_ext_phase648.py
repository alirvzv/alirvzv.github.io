#!/usr/bin/env python3
"""Phase 648 tests: ecc. Textbook small curve + secp256k1 vectors."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def pt(src):
    a = val(src)
    return float(a[0, 0]), float(a[0, 1])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# y^2 = x^3 + 2x + 2 over F17, P = (5,1) (standard textbook curve).
# Hand check: lambda = (3*25+2)/(2) = 77/2; 77 mod17=9, inv2=9,
# lambda=81 mod17=13; x3 = 169-10 = 159 mod17 = 6;
# y3 = 13*(5-6)-1 = -14 mod17 = 3.  So 2P = (6,3).
assert pt("x = ecc('mul', 2, [5 1], 2, 17);") == (6.0, 3.0)
assert pt("x = ecc('add', [5 1], [5 1], 2, 17);") == (6.0, 3.0)
# P + (-P) = infinity; identity element.
import math
r = pt("x = ecc('add', [5 1], [5 16], 2, 17);")
assert math.isinf(r[0]) and math.isinf(r[1])
assert pt("x = ecc('add', [5 1], [Inf Inf], 2, 17);") == (5.0, 1.0)
assert pt("x = ecc('mul', 0, [5 1], 2, 17);")[0] == math.inf
# Order of (5,1) on this curve is 19 (curve has 19 points, prime).
assert float(val("x = ecc('order', [5 1], 2, 2, 17);")[0, 0]) == 19
r = pt("x = ecc('mul', 19, [5 1], 2, 17);")
assert math.isinf(r[0])
assert pt("x = ecc('mul', 20, [5 1], 2, 17);") == (5.0, 1.0)
assert bool(val("x = ecc('oncurve', [5 1], 2, 2, 17);")[0, 0]) is True
assert bool(val("x = ecc('oncurve', [5 2], 2, 2, 17);")[0, 0]) is False

# secp256k1: priv=1 -> generator G; priv=2 -> published 2G.
g = val("k = ecc('pubkey', '1', 'secp256k1'); x = k.pubX;")
assert g == "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
g2x = val("k = ecc('pubkey', '2', 'secp256k1'); x = k.pubX;")
g2y = val("k = ecc('pubkey', '2', 'secp256k1'); x = k.pubY;")
assert g2x == "c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5"
assert g2y == "1ae168fea63dc339a3c58419466ceaee f7f632653266d0e1236431a950cfe52a".replace(" ", "")
# ECDH symmetry with seeded keys, and priv 2 with peer G = 2G x-coord.
src = ("a = ecc('keygen', 'secp256k1', 11); "
       "b = ecc('keygen', 'secp256k1', 22); ")
s1 = val(src + "x = ecc('ecdh', a.priv, b.pubX, b.pubY, 'secp256k1');")
s2 = val(src + "x = ecc('ecdh', b.priv, a.pubX, a.pubY, 'secp256k1');")
assert s1 == s2 and len(s1) == 64
gy = val("k = ecc('pubkey', '1', 'secp256k1'); x = k.pubY;")
assert val(f"x = ecc('ecdh', '2', '{g}', '{gy}', 'secp256k1');") == g2x
# P-256 generator check.
assert val("k = ecc('pubkey', '1', 'prime256v1'); x = k.pubX;") == \
    "6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296"
# Invalid peer point (not on curve) is rejected.
expect_error(f"x = ecc('ecdh', '2', '{g}', '{g}', 'secp256k1');")
expect_error("x = ecc('pubkey', '0', 'secp256k1');")
expect_error("x = ecc('keygen', 'curve25519');")
expect_error("x = ecc('mul', -1, [5 1], 2, 17);")
print("phase 648 ecc: all tests passed")
