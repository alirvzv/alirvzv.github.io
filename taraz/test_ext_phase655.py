#!/usr/bin/env python3
"""Phase 655 tests: zeroknowledge (Schnorr/Fiat-Shamir)."""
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


# Small group by hand: p=23, q=11, g=4 (order 11 since 4^11=1 mod23,
# 4 != 1).  Secret x=3 -> y = 4^3 = 64 mod 23 = 18.
assert pow(4, 11, 23) == 1 and pow(4, 3, 23) == 18
src = "key = zeroknowledge('keygen', 23, 4, 3); "
assert num(src + "x = key.y;") == 18
assert num(src + "x = key.q;") == 11
pr = src + "pr = zeroknowledge('prove', 'salam', 3, 23, 4); "
t = int(num(pr + "x = pr.t;"))
c = int(num(pr + "x = pr.c;"))
s = int(num(pr + "x = pr.s;"))
# Independent verification of the Schnorr equation g^s * y^c = t.
assert pow(4, s, 23) * pow(18, c, 23) % 23 == t
assert bool(val(pr + "x = zeroknowledge('verify', 'salam', key.y, "
                "pr.t, pr.c, pr.s, 23, 4);")[0, 0]) is True
# Wrong message, wrong public key, tampered s all fail.
assert bool(val(pr + "x = zeroknowledge('verify', 'salam!', key.y, "
                "pr.t, pr.c, pr.s, 23, 4);")[0, 0]) is False
assert bool(val(pr + "x = zeroknowledge('verify', 'salam', 9, "
                "pr.t, pr.c, pr.s, 23, 4);")[0, 0]) is False
bad_s = (s + 1) % 11
assert bool(val(pr + f"x = zeroknowledge('verify', 'salam', key.y, "
                f"pr.t, pr.c, {bad_s}, 23, 4);")[0, 0]) is False
# A prover with the wrong secret cannot prove for y=18: proof made
# with x=4 verifies against its own y=4^4=3, not against 18.
pr4 = "pr = zeroknowledge('prove', 'salam', 4, 23, 4); "
assert bool(val(pr4 + "x = zeroknowledge('verify', 'salam', 18, "
                "pr.t, pr.c, pr.s, 23, 4);")[0, 0]) is False
assert bool(val(pr4 + "x = zeroknowledge('verify', 'salam', 3, "
                "pr.t, pr.c, pr.s, 23, 4);")[0, 0]) is True

# Big RFC 3526 group, seeded key.
src2 = "key = zeroknowledge('keygen', 1234); " \
       "pr = zeroknowledge('prove', 'taraz', key.x); "
assert bool(val(src2 + "x = zeroknowledge('verify', 'taraz', key.y, "
                "pr.t, pr.c, pr.s);")[0, 0]) is True
assert bool(val(src2 + "x = zeroknowledge('verify', 'taraz2', key.y, "
                "pr.t, pr.c, pr.s);")[0, 0]) is False
# Deterministic nonce: same secret + message -> identical proof.
t1 = val(src2 + "x = pr.t;")
t2 = val("key = zeroknowledge('keygen', 1234); "
         "pr = zeroknowledge('prove', 'taraz', key.x); x = pr.t;")
assert t1 == t2
# g of wrong order rejected (5 has order 22 mod 23, not 11).
expect_error("x = zeroknowledge('keygen', 23, 5, 3);")
expect_error("x = zeroknowledge('prove', 'm', 0, 23, 4);")
expect_error("x = zeroknowledge('nope');")
print("phase 655 zeroknowledge: all tests passed")
