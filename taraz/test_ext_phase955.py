#!/usr/bin/env python3
"""Phase 955 tests: balloon.  The algorithm is reimplemented
independently here from the spec in the module docstring
(length-prefixed parts, global counter, delta=3) and the
derive output must match byte for byte; salt/parameter
sensitivity, verify and needsrehash are checked."""
import hashlib

from mr import run_source, EvalError


def run(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def reference(password, salt, space, time_cost, delta=3):
    def h(*parts):
        digest = hashlib.sha256()
        for part in parts:
            if isinstance(part, int):
                part = part.to_bytes(8, "big")
            digest.update(len(part).to_bytes(8, "big") + part)
        return digest.digest()

    cnt = 0
    buf = [None] * space
    buf[0] = h(cnt, password, salt)
    cnt += 1
    for i in range(1, space):
        buf[i] = h(cnt, buf[i - 1])
        cnt += 1
    for round_ in range(time_cost):
        for i in range(space):
            buf[i] = h(cnt, buf[i - 1], buf[i])
            cnt += 1
            for d in range(delta):
                other = int.from_bytes(
                    h(cnt, salt, round_, i, d), "big") % space
                cnt += 1
                buf[i] = h(cnt, buf[i], buf[other])
                cnt += 1
    return buf[-1].hex()


salt_hex = "00112233445566778899aabbccddeeff"
expected = reference(b"correct horse", bytes.fromhex(salt_hex),
                     64, 3)
env = run(f"raw = balloon('derive', 'correct horse', "
          f"'{salt_hex}', 64, 3);")
assert env["raw"] == expected
# Deterministic; every input matters.
env = run(f"a = balloon('derive', 'correct horse', "
          f"'{salt_hex}', 64, 3); "
          f"b = balloon('derive', 'correct horse', "
          f"'{salt_hex}', 64, 3); "
          f"c = balloon('derive', 'correct horse', "
          f"'{salt_hex}', 65, 3); "
          f"d = balloon('derive', 'correct horse', "
          f"'{salt_hex}', 64, 4); "
          "e = balloon('derive', 'wrong horse', "
          f"'{salt_hex}', 64, 3); "
          "f = balloon('derive', 'correct horse', "
          "'ffeeddccbbaa99887766554433221100', 64, 3);")
assert env["a"] == env["b"] == expected
assert len({env[k] for k in "acdef"}) == 5

# Encoded form round-trips; fixed salt is reproducible.
env = run("h = balloon('hash', 'pw', 128, 2, "
          f"'{salt_hex}'); "
          "ok = balloon('verify', 'pw', h); "
          "bad = balloon('verify', 'nope', h); "
          "h2 = balloon('hash', 'pw', 128, 2, "
          f"'{salt_hex}'); "
          "up = balloon('needsrehash', h, 8192, 3); "
          "same = balloon('needsrehash', h, 128, 2); "
          "down = balloon('needsrehash', h, 64, 1);")
assert env["h"].startswith("$balloon$s=128,t=2$")
assert env["h"] == env["h2"]
assert bool(env["ok"][0, 0]) is True
assert bool(env["bad"][0, 0]) is False
assert bool(env["up"][0, 0]) is True
assert bool(env["same"][0, 0]) is False
assert bool(env["down"][0, 0]) is False
# Random salt: two hashes of one password differ, both verify.
env = run("h1 = balloon('hash', 'pw', 128, 2); "
          "h2 = balloon('hash', 'pw', 128, 2); "
          "ok1 = balloon('verify', 'pw', h1); "
          "ok2 = balloon('verify', 'pw', h2);")
assert env["h1"] != env["h2"]
assert bool(env["ok1"][0, 0]) is True
assert bool(env["ok2"][0, 0]) is True
# Tampered digest fails.
env = run("h = balloon('hash', 'pw', 64, 1, "
          f"'{salt_hex}');")
h = env["h"]
tampered = h[:-2] + ("AA" if not h.endswith("AA") else "BB")
env = run(f"ok = balloon('verify', 'pw', '{tampered}');")
assert bool(env["ok"][0, 0]) is False

expect_error("h = balloon('hash', 'pw', 0, 3);")
expect_error("h = balloon('hash', 'pw', 128);")
expect_error("ok = balloon('verify', 'pw', 'not-a-hash');")
expect_error("raw = balloon('derive', 'pw', 'zz', 64, 3);")
expect_error("x = balloon('bogus');")
print("phase 955 balloon: all tests passed")
