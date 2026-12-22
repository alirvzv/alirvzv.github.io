#!/usr/bin/env python3
"""Phase 658 tests: jwt. The canonical jwt.io HS256 vector."""
import base64
import json

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


payload = '{"sub":"1234567890","name":"John Doe","iat":1516239022}'
secret = "your-256-bit-secret"
expected = ("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0"
            "IjoxNTE2MjM5MDIyfQ."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c")
# MATLAB single-quoted JSON: double quotes inside are literal.
token = val(f"x = jwt('sign', '{payload}', '{secret}');")
assert token == expected, token

src = f"info = jwt('verify', '{token}', '{secret}', 1516239022); "
assert bool(val(src + "x = info.valid;")[0, 0]) is True
assert val(src + "x = info.payload;") == payload
assert val(src + "x = info.reason;") == ""
# Wrong secret -> bad-signature.
src_w = f"info = jwt('verify', '{token}', 'wrong-secret', 1516239022); "
assert bool(val(src_w + "x = info.valid;")[0, 0]) is False
assert val(src_w + "x = info.reason;") == "bad-signature"
# Tampered payload (re-encoded, old signature) -> bad-signature.
parts = token.split(".")
forged_payload = base64.urlsafe_b64encode(
    b'{"sub":"admin","iat":1516239022}').decode().rstrip("=")
forged = f"{parts[0]}.{forged_payload}.{parts[2]}"
src_f = f"info = jwt('verify', '{forged}', '{secret}', 1516239022); "
assert val(src_f + "x = info.reason;") == "bad-signature"
# alg=none token is rejected before signature checking.
none_header = base64.urlsafe_b64encode(
    b'{"alg":"none","typ":"JWT"}').decode().rstrip("=")
none_token = f"{none_header}.{parts[1]}.AAAA"
src_n = f"info = jwt('verify', '{none_token}', '{secret}', 1516239022); "
assert bool(val(src_n + "x = info.valid;")[0, 0]) is False
assert val(src_n + "x = info.reason;") == "alg-not-hs256"
# exp / nbf enforcement with leeway.
exp_payload = '{"sub":"1","exp":1000,"nbf":500}'
tok2 = val(f"x = jwt('sign', '{exp_payload}', 's3cret');")
for now, leeway, reason in [(750, 0, ""), (1001, 0, "expired"),
                            (1001, 5, ""), (499, 0, "not-yet-valid"),
                            (499, 5, "")]:
    s = (f"info = jwt('verify', '{tok2}', 's3cret', {now}, {leeway}); "
         "x = info.reason;")
    assert val(s) == reason, (now, leeway)
# decode without trust.
assert val(f"info = jwt('decode', '{token}'); x = info.header;") == \
    '{"alg":"HS256","typ":"JWT"}'
expect_error("x = jwt('sign', 'not json', 'secret');")
expect_error("x = jwt('sign', '[1,2]', 'secret');")
expect_error("x = jwt('verify', 'only.two', 'secret');")
expect_error("x = jwt('nope', 'a', 'b');")
print("phase 658 jwt: all tests passed")
