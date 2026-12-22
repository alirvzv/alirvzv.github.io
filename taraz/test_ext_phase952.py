#!/usr/bin/env python3
"""Phase 952 tests: elgamal.  Hand example p=23, g=5, x=6:
y=5^6=8 mod 23.  m=7, r=3: c=(5^3, 7*8^3)=(10,19) mod 23.
m2=3, r2=2: c=(2,8).  Product decrypts to 21, square to 49
mod 23 = 3.  A seeded 128-bit group is checked independently."""
from mr import run_source, EvalError


def run(src):
    return run_source(src).env


def struct(env, var):
    return env[var].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


env = run("key = elgamal('keygen', 23, 5, 6); "
          "c = elgamal('encrypt', 7, key.p, key.g, key.y, 3); "
          "out = elgamal('decrypt', c.c1, c.c2, key.p, key.x);")
key, c = struct(env, "key"), struct(env, "c")
assert int(key["y"], 16) == 8
assert (int(c["c1"], 16), int(c["c2"], 16)) == (10, 19)
assert float(struct(env, "out")["m"][0, 0]) == 7

SETUP = ("key = elgamal('keygen', 23, 5, 6); "
         "ca = elgamal('encrypt', 7, key.p, key.g, key.y, 3); "
         "cb = elgamal('encrypt', 3, key.p, key.g, key.y, 2); ")
env = run(SETUP + "prod = elgamal('multiply', ca.c1, ca.c2, "
          "cb.c1, cb.c2, key.p); "
          "out = elgamal('decrypt', prod.c1, prod.c2, key.p, "
          "key.x); "
          "sq = elgamal('power', ca.c1, ca.c2, key.p, 2); "
          "out2 = elgamal('decrypt', sq.c1, sq.c2, key.p, key.x); "
          "re = elgamal('rerandomize', ca.c1, ca.c2, key.p, "
          "key.g, key.y, 4); "
          "out3 = elgamal('decrypt', re.c1, re.c2, key.p, key.x);")
prod = struct(env, "prod")
# (10*2, 19*8) mod 23 = (20, 14)
assert (int(prod["c1"], 16), int(prod["c2"], 16)) == (20, 14)
assert float(struct(env, "out")["m"][0, 0]) == 21
assert float(struct(env, "out2")["m"][0, 0]) == 49 % 23
re_c = struct(env, "re")
assert (re_c["c1"], re_c["c2"]) != ("a", "13")  # fresh ciphertext
assert float(struct(env, "out3")["m"][0, 0]) == 7
# Independent decryption of the product ciphertext.
assert 14 * pow(pow(20, 6, 23), -1, 23) % 23 == 21

# Seeded generated group: homomorphism on larger values.
env = run("key = elgamal('keygen', 128, 42); "
          "ca = elgamal('encrypt', 12345, key.p, key.g, key.y, "
          "999); "
          "cb = elgamal('encrypt', 678, key.p, key.g, key.y, "
          "555); "
          "prod = elgamal('multiply', ca.c1, ca.c2, cb.c1, "
          "cb.c2, key.p); "
          "out = elgamal('decrypt', prod.c1, prod.c2, key.p, "
          "key.x); "
          "cube = elgamal('power', ca.c1, ca.c2, key.p, 3); "
          "out2 = elgamal('decrypt', cube.c1, cube.c2, key.p, "
          "key.x);")
key = struct(env, "key")
p, q, g = (int(key[f], 16) for f in ("p", "q", "g"))
assert p == 2 * q + 1 and pow(g, q, p) == 1
assert float(struct(env, "out")["m"][0, 0]) == 12345 * 678
assert float(struct(env, "out2")["m"][0, 0]) == 12345 ** 3
# Same plaintext, different r -> different ciphertext.
env = run("key = elgamal('keygen', 128, 42); "
          "ca = elgamal('encrypt', 42, key.p, key.g, key.y, 1); "
          "cb = elgamal('encrypt', 42, key.p, key.g, key.y, 2);")
assert struct(env, "ca")["c1"] != struct(env, "cb")["c1"]

expect_error("c = elgamal('encrypt', 0, 23, 5, 8, 3);")
expect_error("c = elgamal('encrypt', 23, 23, 5, 8, 3);")
expect_error("key = elgamal('keygen', 8);")
expect_error("out = elgamal('decrypt', '0', '5', 23, 6);")
expect_error("x = elgamal('bogus');")
print("phase 952 elgamal: all tests passed")
