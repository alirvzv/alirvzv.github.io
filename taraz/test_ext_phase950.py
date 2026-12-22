#!/usr/bin/env python3
"""Phase 950 tests: capsec.  The HMAC chain is recomputed
independently here; attenuation narrows without the key,
widening is refused at attenuate time and forged widened
caveats fail verify even with a self-consistent payload."""
import base64
import hashlib
import hmac as hmac_mod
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


def caveat_bytes(g):
    return json.dumps(g, separators=(",", ":"),
                      sort_keys=True).encode()


SETUP = ("tok = capsec('mint', 'issuer-key', '/data', 3, 5000); "
         "tok2 = capsec('attenuate', tok, '/data/report', 1, "
         "4000); ")
env = run(SETUP)
tok, tok2 = env["tok"], env["tok2"]

# Independent chain check on the attenuated token.
payload = json.loads(unb64url(tok2.split(".")[0]))
sig = hmac_mod.new(b"issuer-key", caveat_bytes(payload["base"]),
                   hashlib.sha256).digest()
for caveat in payload["caveats"]:
    sig = hmac_mod.new(sig, caveat_bytes(caveat),
                       hashlib.sha256).digest()
assert unb64url(tok2.split(".")[1]) == sig
assert payload["base"] == {"res": "/data", "rights": 3,
                           "exp": 5000}
assert payload["caveats"] == [{"res": "/data/report",
                               "rights": 1, "exp": 4000}]


def verify(tok_expr, resource, right, now, key="issuer-key"):
    env = run(SETUP + f"info = capsec('verify', {tok_expr}, "
              f"'{key}', '{resource}', {right}, {now});")
    info = struct(env, "info")
    return float(info["valid"][0, 0]), info["reason"]


assert verify("tok", "/data/anything", 2, 1000) == (1, "ok")
assert verify("tok", "/data", 1, 4999) == (1, "ok")
assert verify("tok", "/data", 1, 5000) == (0, "expired")
assert verify("tok", "/etc/passwd", 1, 1000) == (0, "resource")
assert verify("tok", "/data", 4, 1000) == (0, "right")
assert verify("tok2", "/data/report/q1", 1, 1000) == (1, "ok")
assert verify("tok2", "/data/report", 2, 1000) == (0, "right")
assert verify("tok2", "/data/other", 1, 1000) == (0, "resource")
assert verify("tok2", "/data/report", 1, 4000) == (0, "expired")
assert verify("tok", "/data", 1, 1000, key="wrong") == \
    (0, "signature")

# Effective grant is reported.
env = run(SETUP + "info = capsec('verify', tok2, 'issuer-key', "
          "'/data/report', 1, 1000);")
info = struct(env, "info")
assert float(info["rights"][0, 0]) == 1
assert float(info["exp"][0, 0]) == 4000
assert info["resource"] == "/data/report"

# Widening refused at attenuate time (no key needed to try).
expect_error(SETUP + "x = capsec('attenuate', tok2, "
             "'/data/report', 3, 4000);")      # rights back up
expect_error(SETUP + "x = capsec('attenuate', tok2, "
             "'/data/report', 1, 4500);")      # later expiry
expect_error(SETUP + "x = capsec('attenuate', tok2, "
             "'/data', 1, 4000);")             # broader resource
expect_error(SETUP + "x = capsec('attenuate', tok, '/data', "
             "7, 5000);")                      # new right bit

# Forged widened caveat: attacker rewrites payload, keeps old
# signature -> signature failure.  Attacker who re-chains from
# the visible signature with a widening caveat gets 'widened'.
forged = dict(payload)
forged["caveats"] = [{"res": "/", "rights": 15, "exp": 99999}]
forged_tok = b64url(json.dumps(
    forged, separators=(",", ":"),
    sort_keys=True).encode()) + "." + tok2.split(".")[1]
env = run(f"info = capsec('verify', '{forged_tok}', "
          "'issuer-key', '/etc', 8, 1000);")
info = struct(env, "info")
assert float(info["valid"][0, 0]) == 0
assert info["reason"] == "signature"

# Chained-from-visible-sig widening: sig' = HMAC(sig, caveat)
# is computable by the holder, so verify must catch the
# widening itself.
wide = {"res": "/data", "rights": 3, "exp": 5000}
sig2 = hmac_mod.new(unb64url(tok2.split(".")[1]),
                    caveat_bytes(wide), hashlib.sha256).digest()
payload2 = {"base": payload["base"],
            "caveats": payload["caveats"] + [wide]}
tok3 = b64url(json.dumps(payload2, separators=(",", ":"),
                         sort_keys=True).encode()) + "." \
    + b64url(sig2)
env = run(f"info = capsec('verify', '{tok3}', 'issuer-key', "
          "'/data', 2, 1000);")
info = struct(env, "info")
assert float(info["valid"][0, 0]) == 0
assert info["reason"] == "widened"

expect_error(SETUP + "info = capsec('verify', tok, "
             "'issuer-key', '/data', 3, 1000);")  # right not 1 bit
expect_error("tok = capsec('mint', 'k', '/d', -1, 100);")
expect_error("x = capsec('bogus');")
print("phase 950 capsec: all tests passed")
