#!/usr/bin/env python3
"""Phase 951 tests: vss (Feldman).  Hand example p=23, q=11,
g=2 (order 11), secret 5, f(x)=5+3x mod 11: shares
(1,8), (2,0), (3,3); commitments 2^5=9, 2^3=8 mod 23.
A larger seeded instance is checked with independent pow()
arithmetic here."""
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


env = run("sh = vss('split', 5, 2, 3, 23, 11, 2, [3]);")
sh = struct(env, "sh")
assert sh["x"].tolist() == [[1, 2, 3]]
assert sh["y"].data[0] == ["8", "0", "3"]
assert sh["commitments"].data[0] == ["9", "8"]
# Independent share check: g^y ?= C0 * C1^x (mod 23).
for x, y in ((1, 8), (2, 0), (3, 3)):
    assert pow(2, y, 23) == 9 * pow(8, x, 23) % 23

SETUP = "sh = vss('split', 5, 2, 3, 23, 11, 2, [3]); "
env = run(SETUP + "a = vss('verify', 1, sh.y{1}, "
          "sh.commitments, 23, 2); "
          "b = vss('verify', 2, sh.y{2}, sh.commitments, 23, 2); "
          "bad = vss('verify', 1, '9', sh.commitments, 23, 2); "
          "out = vss('combine', [1 3], {sh.y{1}, sh.y{3}}, 11); "
          "out2 = vss('combine', [2 3], {sh.y{2}, sh.y{3}}, 11);")
assert bool(env["a"][0, 0]) is True
assert bool(env["b"][0, 0]) is True
assert bool(env["bad"][0, 0]) is False     # corrupted share
assert float(struct(env, "out")["secret"][0, 0]) == 5
assert float(struct(env, "out2")["secret"][0, 0]) == 5
# One share alone interpolates to itself, not the secret.
env = run(SETUP + "out = vss('combine', [1], {sh.y{1}}, 11);")
assert float(struct(env, "out")["secret"][0, 0]) == 8

# Seeded larger instance: params + split, verify all shares
# independently, combine a subset, reject a tampered share.
env = run("par = vss('params', 128, 42); "
          "sh = vss('split', 123456789, 3, 5, par.p, par.q, "
          "par.g, 7);")
par, sh = struct(env, "par"), struct(env, "sh")
p, q, g = (int(par[f], 16) for f in ("p", "q", "g"))
assert p == 2 * q + 1 and pow(g, q, p) == 1 and g != 1
commitments = [int(c, 16) for c in sh["commitments"].data[0]]
ys = [int(y, 16) for y in sh["y"].data[0]]
assert len(commitments) == 3 and len(ys) == 5
for x, y in enumerate(ys, start=1):
    rhs = 1
    for j, c in enumerate(commitments):
        rhs = rhs * pow(c, x ** j, p) % p
    assert pow(g, y, p) == rhs
# Commitment 0 hides but binds the secret: g^secret.
assert commitments[0] == pow(g, 123456789, p)
env = run("par = vss('params', 128, 42); "
          "sh = vss('split', 123456789, 3, 5, par.p, par.q, "
          "par.g, 7); "
          "out = vss('combine', [2 4 5], "
          "{sh.y{2}, sh.y{4}, sh.y{5}}, par.q); "
          "bad = vss('verify', 2, 'deadbeef', sh.commitments, "
          "par.p, par.g);")
assert float(struct(env, "out")["secret"][0, 0]) == 123456789
assert bool(env["bad"][0, 0]) is False

expect_error("sh = vss('split', 5, 2, 3, 24, 11, 2, [3]);")
expect_error("sh = vss('split', 5, 2, 3, 23, 11, 5, [3]);")
# g=5 has order 22, not 11.
expect_error("sh = vss('split', 11, 2, 3, 23, 11, 2, [3]);")
expect_error("sh = vss('split', 5, 4, 3, 23, 11, 2, [3 1 2]);")
expect_error("par = vss('params', 8);")
expect_error("x = vss('bogus');")
print("phase 951 vss: all tests passed")
