#!/usr/bin/env python3
"""Phase 363 tests: FIPS 180-4 / RFC 4231 / RFC 7914 test vectors."""
from mr import run_source, EvalError


def val(src):
    return run_source(src).env["x"]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# FIPS 180-4 SHA-512("abc")
assert val("x = sha512('abc');") == (
    "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
    "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f")
assert len(val("x = sha512('');")) == 128
# RFC 4231 HMAC-SHA-256, key="key" msg="The quick brown fox..."
assert val("x = hmac('key', 'The quick brown fox jumps over the lazy dog');") == (
    "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8")
# HMAC-SHA-512 length and determinism
h = val("x = hmac('k', 'm', 'sha512');")
assert len(h) == 128 and h == val("x = hmac('k', 'm', 'sha-512');")
assert h != val("x = hmac('k2', 'm', 'sha512');")
# RFC 7914 PBKDF2-HMAC-SHA256, P="password" S="salt" c=1 dkLen=32
assert val("x = pbkdf2('password', 'salt', 1, 32);") == (
    "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b")
assert len(val("x = pbkdf2('p', 's', 10, 16);")) == 32
# more iterations -> different key
assert val("x = pbkdf2('p','s',1,32);") != val("x = pbkdf2('p','s',2,32);")
expect_error("x = hmac('k', 'm', 'md5');")
expect_error("x = pbkdf2('p', '', 10);")
expect_error("x = pbkdf2('p', 's', 0);")
expect_error("x = sha512(42);")
print("phase 363 sha512/hmac/pbkdf2: all tests passed")
