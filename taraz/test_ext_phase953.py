#!/usr/bin/env python3
"""Phase 953 tests: zkor.  p=23, q=11, g=2; y1=2^3=8,
y2=2^7=13.  Both branches prove; the transcript equations
and the Fiat-Shamir challenge are recomputed independently
here; tampering and wrong message/secret fail."""
import hashlib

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


def challenge(p, q, g, y1, y2, t1, t2, msg):
    h = hashlib.sha256()
    h.update(b"taraz-zkor-v1")
    for v in (p, q, g, y1, y2, t1, t2):
        raw = v.to_bytes(max(1, (v.bit_length() + 7) // 8), "big")
        h.update(len(raw).to_bytes(4, "big") + raw)
    data = msg.encode()
    h.update(len(data).to_bytes(4, "big") + data)
    return int.from_bytes(h.digest(), "big") % q


for which, secret in ((1, 3), (2, 7)):
    env = run(f"pr = zkor('prove', {secret}, {which}, 8, 13, "
              "23, 11, 2, 'vote', 42); "
              "ok = zkor('verify', 8, 13, pr.t1, pr.t2, pr.c1, "
              "pr.c2, pr.s1, pr.s2, 23, 11, 2, 'vote');")
    assert bool(env["ok"][0, 0]) is True
    pr = struct(env, "pr")
    t1, t2, c1, c2, s1, s2 = (int(pr[f], 16) for f in
                               ("t1", "t2", "c1", "c2", "s1", "s2"))
    # Independent transcript check.
    assert pow(2, s1, 23) * pow(8, c1, 23) % 23 == t1
    assert pow(2, s2, 23) * pow(13, c2, 23) % 23 == t2
    assert (c1 + c2) % 11 == challenge(23, 11, 2, 8, 13,
                                       t1, t2, "vote")

SETUP = ("pr = zkor('prove', 3, 1, 8, 13, 23, 11, 2, 'vote', "
         "42); ")
# Wrong message binds the proof: challenge changes.
env = run(SETUP + "ok = zkor('verify', 8, 13, pr.t1, pr.t2, "
          "pr.c1, pr.c2, pr.s1, pr.s2, 23, 11, 2, 'other');")
assert bool(env["ok"][0, 0]) is False
# Tampered response s1.
env = run(SETUP + "ok = zkor('verify', 8, 13, pr.t1, pr.t2, "
          "pr.c1, pr.c2, '0', pr.s2, 23, 11, 2, 'vote');")
assert bool(env["ok"][0, 0]) is False
# Swapped public keys fail.
env = run(SETUP + "ok = zkor('verify', 13, 8, pr.t1, pr.t2, "
          "pr.c1, pr.c2, pr.s1, pr.s2, 23, 11, 2, 'vote');")
assert bool(env["ok"][0, 0]) is False
# Out-of-range challenge value is a clean false, not an error.
env = run(SETUP + "ok = zkor('verify', 8, 13, pr.t1, pr.t2, "
          "'b', pr.c2, pr.s1, pr.s2, 23, 11, 2, 'vote');")
assert bool(env["ok"][0, 0]) is False

# Keypair helper and seeded reproducibility.
env = run("kp = zkor('keypair', 3, 23, 11, 2);")
assert struct(env, "kp")["y"] == "8"
env1 = run(SETUP)
env2 = run(SETUP)
assert struct(env1, "pr")["t1"] == struct(env2, "pr")["t1"]
env3 = run("pr = zkor('prove', 3, 1, 8, 13, 23, 11, 2, "
           "'vote', 43);")
assert struct(env3, "pr")["t1"] != struct(env1, "pr")["t1"]

# Larger group via vss params (cross-phase composition).
env = run("par = vss('params', 128, 42); "
          "kp = zkor('keypair', 987654321, par.p, par.q, par.g); "
          "kp2 = zkor('keypair', 12345, par.p, par.q, par.g); "
          "pr = zkor('prove', 987654321, 1, kp.y, kp2.y, par.p, "
          "par.q, par.g, 'ballot', 7); "
          "ok = zkor('verify', kp.y, kp2.y, pr.t1, pr.t2, pr.c1, "
          "pr.c2, pr.s1, pr.s2, par.p, par.q, par.g, 'ballot');")
assert bool(env["ok"][0, 0]) is True

expect_error("pr = zkor('prove', 4, 1, 8, 13, 23, 11, 2);")
# secret does not match branch
expect_error("pr = zkor('prove', 3, 3, 8, 13, 23, 11, 2);")
expect_error("kp = zkor('keypair', 3, 24, 11, 2);")
expect_error("x = zkor('bogus');")
print("phase 953 zkor: all tests passed")
