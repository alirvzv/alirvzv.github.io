#!/usr/bin/env python3
"""Phase 649 tests: diffiehellman. Classic p=23 + RFC 3526 group."""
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


# Classic example: p=23, g=5, a=6 -> A=5^6 mod23=8;
# b=15 -> B=5^15 mod23=19; shared = 19^6 = 8^15 = 2 (mod 23).
src = "[s, info] = diffiehellman(23, 5, 6, 15); "
assert num(src + "x = s;") == 2
assert num(src + "x = info.pubA;") == 8
assert num(src + "x = info.pubB;") == 19
# Independent check of the same arithmetic.
assert pow(5, 6, 23) == 8 and pow(5, 15, 23) == 19
assert pow(19, 6, 23) == pow(8, 15, 23) == 2

# RFC 3526 group: p is the published 2048-bit safe prime; verify
# primality of p and (p-1)/2 independently (Miller-Rabin, few bases).
p_hex = val("pr = diffiehellman('params'); x = pr.p;")
assert p_hex.startswith("ffffffffffffffffc90fdaa22168c234c4c6628b80dc1cd1")
assert p_hex.endswith("a8aacaa68ffffffffffffffff")
p = int(p_hex, 16)
assert p.bit_length() == 2048


def is_prime(n):
    if n < 2:
        return False
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


assert is_prime(p) and is_prime((p - 1) // 2)

# Seeded keygen symmetry on the big group.
src2 = ("a = diffiehellman('keygen', 101); "
        "b = diffiehellman('keygen', 202); ")
s1 = val(src2 + "x = diffiehellman('shared', a.priv, b.pub);")
s2 = val(src2 + "x = diffiehellman('shared', b.priv, a.pub);")
assert s1 == s2
# Independent recomputation from the returned keys.
priv_a = int(val(src2 + "x = a.priv;"), 16)
pub_b = int(val(src2 + "x = b.pub;"), 16)
assert int(s1, 16) == pow(pub_b, priv_a, p)
assert pow(2, priv_a, p) == int(val(src2 + "x = a.pub;"), 16)

# Peer validation: 1 and p-1 out of range; a quadratic non-residue
# (outside the order-q subgroup) is rejected.  Find one in Python.
q = (p - 1) // 2
nonres = next(y for y in range(2, 100) if pow(y, q, p) != 1)
expect_error("x = diffiehellman('shared', '1234', '1');")
expect_error(f"x = diffiehellman('shared', '1234', '{p - 1:x}');")
expect_error(f"x = diffiehellman('shared', '1234', '{nonres:x}');")
expect_error("x = diffiehellman(23, 1, 6, 15);")   # g too small
expect_error("x = diffiehellman('nope');")
print("phase 649 diffiehellman: all tests passed")
