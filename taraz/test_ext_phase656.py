#!/usr/bin/env python3
"""Phase 656 tests: passwordhash. PBKDF2 known vector + round trips."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Published PBKDF2-HMAC-SHA256 vector: P="password", S="salt", c=1,
# dkLen=32 -> 120fb6cf... (also c=2 -> ae4d0c95...).
assert val("x = passwordhash('derive', 'password', 'salt', 1, 32);") == \
    "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
assert val("x = passwordhash('derive', 'password', 'salt', 2, 32);") == \
    "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"
assert val("x = passwordhash('derive', 'password', 'salt', 4096, 32);") == \
    "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a"

# Encoded round trip at low test cost; format carries parameters.
h = val("x = passwordhash('hash', 'salam-secret', 'pbkdf2', 1000);")
assert h.startswith("$pbkdf2-sha256$i=1000$")
assert bool(val(f"x = passwordhash('verify', 'salam-secret', "
                f"'{h}');")[0, 0]) is True
assert bool(val(f"x = passwordhash('verify', 'wrong', '{h}');")[0, 0]) \
    is False
# Random salt: two hashes of one password differ, both verify.
h2 = val("x = passwordhash('hash', 'salam-secret', 'pbkdf2', 1000);")
assert h != h2
assert bool(val(f"x = passwordhash('verify', 'salam-secret', "
                f"'{h2}');")[0, 0]) is True
# Fixed salt is deterministic (test-only path).
ha = val("x = passwordhash('hash', 'pw', 'pbkdf2', 100, 'salt1234');")
hb = val("x = passwordhash('hash', 'pw', 'pbkdf2', 100, 'salt1234');")
assert ha == hb
# scrypt round trip at ln=10 (fast) and wrong password.
hs = val("x = passwordhash('hash', 'salam-secret', 'scrypt', 10);")
assert hs.startswith("$scrypt$ln=10,r=8,p=1$")
assert bool(val(f"x = passwordhash('verify', 'salam-secret', "
                f"'{hs}');")[0, 0]) is True
assert bool(val(f"x = passwordhash('verify', 'nope', '{hs}');")[0, 0]) \
    is False
# Tampered derived key fails; malformed encoding errors.
parts = h.split("$")
parts[4] = ("A" if parts[4][0] != "A" else "B") + parts[4][1:]
tampered = "$".join(parts)
assert bool(val(f"x = passwordhash('verify', 'salam-secret', "
                f"'{tampered}');")[0, 0]) is False
expect_error("x = passwordhash('verify', 'pw', 'not-a-hash');")
expect_error("x = passwordhash('hash', '', 'pbkdf2', 100);")
expect_error("x = passwordhash('hash', 'pw', 'md5');")
expect_error("x = passwordhash('nope', 'pw');")
print("phase 656 passwordhash: all tests passed")
