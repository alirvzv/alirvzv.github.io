#!/usr/bin/env python3
"""Phase 654 tests: homomorphic (Paillier). Properties + hand keys."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src):
    return float(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Hand-built tiny Paillier: p=7, q=11, n=77, g=78,
# lambda=lcm(6,10)=30, mu = 30^-1 mod 77 = 18 (30*18=540=7*77+1).
# Encrypt m=5 with r=2 by hand in Python, decrypt via the builtin.
n, lam, mu = 77, 30, 18
c = pow(n + 1, 5, n * n) * pow(2, n, n * n) % (n * n)
assert num(f"x = homomorphic('decrypt', '{c:x}', '{n:x}', "
           f"'{lam:x}', '{mu:x}');") == 5
# Homomorphic add by hand: enc(5)*enc(9) decrypts to 14.
c9 = pow(n + 1, 9, n * n) * pow(3, n, n * n) % (n * n)
cadd = val(f"x = homomorphic('add', '{c:x}', '{c9:x}', '{n:x}');")
assert int(cadd, 16) == c * c9 % (n * n)
assert num(f"x = homomorphic('decrypt', '{cadd}', '{n:x}', "
           f"'{lam:x}', '{mu:x}');") == 14
# Scalar multiply: enc(5)^7 decrypts to 35; negative scalar wraps.
cmul = val(f"x = homomorphic('mulscalar', '{c:x}', 7, '{n:x}');")
assert num(f"x = homomorphic('decrypt', '{cmul}', '{n:x}', "
           f"'{lam:x}', '{mu:x}');") == 35
cneg = val(f"x = homomorphic('mulscalar', '{c:x}', -1, '{n:x}');")
assert num(f"x = homomorphic('decrypt', '{cneg}', '{n:x}', "
           f"'{lam:x}', '{mu:x}');") == 77 - 5

# Seeded 512-bit key: round trip and homomorphism at scale.
src = "key = homomorphic('keygen', 512, 5); "
assert num(src + "c = homomorphic('encrypt', 42, key.n); "
           "x = homomorphic('decrypt', c, key.n, key.lambda, "
           "key.mu);") == 42
assert num(src + "c1 = homomorphic('encrypt', 1000, key.n); "
           "c2 = homomorphic('encrypt', 234, key.n); "
           "x = homomorphic('decrypt', homomorphic('add', c1, c2, "
           "key.n), key.n, key.lambda, key.mu);") == 1234
assert num(src + "c1 = homomorphic('encrypt', 6, key.n); "
           "x = homomorphic('decrypt', homomorphic('mulscalar', "
           "c1, 7, key.n), key.n, key.lambda, key.mu);") == 42
# Randomized encryption: same plaintext, different ciphertexts.
ca = val(src + "x = homomorphic('encrypt', 42, key.n);")
cb = val(src + "x = homomorphic('encrypt', 42, key.n);")
assert ca != cb
expect_error("x = homomorphic('keygen', 128);")
expect_error("x = homomorphic('decrypt', '0', '4d', '1e', '12');")
expect_error("x = homomorphic('nope');")
print("phase 654 homomorphic: all tests passed")
