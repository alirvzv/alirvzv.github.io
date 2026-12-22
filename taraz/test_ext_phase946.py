#!/usr/bin/env python3
"""Phase 946 tests: jwtrs256.  The signature is checked
independently here with pow() and a hand-built PKCS#1 v1.5
encoding; tampering, alg confusion, expiry, aud and iss are
each rejected with their reason."""
import base64
import hashlib
import json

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


def b64url(raw):
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def unb64url(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


env = run("key = jwtrs256('keygen', 512, 42);")
key = struct(env, "key")
n, e, d = (int(key[f], 16) for f in ("n", "e", "d"))
assert e == 65537
assert n.bit_length() == 512
# RSA identity on a probe message, independent of the builtin.
assert pow(pow(12345, e, n), d, n) == 12345
# Seeded keygen is reproducible.
env2 = run("key = jwtrs256('keygen', 512, 42);")
assert struct(env2, "key")["n"] == key["n"]

payload = '{"sub":"u1","exp":2000,"nbf":100,"aud":"api","iss":"taraz"}'
env = run(
    "key = jwtrs256('keygen', 512, 42);"
    f"tok = jwtrs256('sign', '{payload}', key.n, key.d, 'kid-1');"
    "info = jwtrs256('verify', tok, key.n, key.e, 1000, 'api', "
    "'taraz');"
    "dec = jwtrs256('decode', tok);")
tok = env["tok"]
info = struct(env, "info")
assert float(info["valid"][0, 0]) == 1
assert info["reason"] == "ok"
assert json.loads(info["claims"])["sub"] == "u1"
dec = struct(env, "dec")
assert dec["kid"] == "kid-1"
assert json.loads(dec["header"])["alg"] == "RS256"

# Independent signature check: EM = 00 01 FF..FF 00 DigestInfo H.
head, body, sig = tok.split(".")
k = (n.bit_length() + 7) // 8
em = pow(int.from_bytes(unb64url(sig), "big"), e, n).to_bytes(k, "big")
digest_info = bytes.fromhex(
    "3031300d060960864801650304020105000420")
digest = hashlib.sha256(f"{head}.{body}".encode()).digest()
assert em[:2] == b"\x00\x01"
assert em[-len(digest_info) - 32:] == digest_info + digest
assert set(em[2:-len(digest_info) - 33]) == {0xFF}
assert em[-len(digest_info) - 33] == 0

base = ("key = jwtrs256('keygen', 512, 42);"
        f"tok = jwtrs256('sign', '{payload}', key.n, key.d);")


def verify_reason(extra, tok_expr="tok"):
    env = run(base + f"info = jwtrs256('verify', {tok_expr}, "
              f"key.n, key.e, {extra});")
    info = struct(env, "info")
    return float(info["valid"][0, 0]), info["reason"]


assert verify_reason("2000") == (0, "expired")      # now == exp
assert verify_reason("99") == (0, "not-yet-valid")  # now < nbf
assert verify_reason("1000, 'web'") == (0, "aud")
assert verify_reason("1000, 'api', 'other'") == (0, "iss")
assert verify_reason("1000, 'api', 'taraz'") == (1, "ok")

# Tampered payload: same signature, different claims.
forged_body = b64url(b'{"sub":"admin","exp":9999999999}')
env = run(base + f"info = jwtrs256('verify', "
          f"'{head}.{forged_body}.{sig}', key.n, key.e, 1000);")
info = struct(env, "info")
assert float(info["valid"][0, 0]) == 0
assert info["reason"] == "signature"

# alg=none token with empty signature is rejected by the pin.
none_tok = (b64url(b'{"alg":"none","typ":"JWT"}') + "."
            + b64url(b'{"sub":"admin"}') + ".")
env = run(base + f"info = jwtrs256('verify', '{none_tok}', "
          "key.n, key.e, 1000);")
info = struct(env, "info")
assert float(info["valid"][0, 0]) == 0
assert info["reason"] == "alg"

# Wrong public key fails the signature check.
env = run(base + "other = jwtrs256('keygen', 512, 7);"
          "info = jwtrs256('verify', tok, other.n, other.e, 1000);")
assert struct(env, "info")["reason"] == "signature"

expect_error("key = jwtrs256('keygen', 256);")
expect_error("key = jwtrs256('keygen', 511);")
expect_error("tok = jwtrs256('sign', 'not json', 'abcd', '1234');")
expect_error("info = jwtrs256('decode', 'only.two');")
expect_error("x = jwtrs256('bogus');")
print("phase 946 jwtrs256: all tests passed")
