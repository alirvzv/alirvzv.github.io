#!/usr/bin/env python3
"""Phase 659 tests: tls_handshake. RFC 7748 + RFC 5869 vectors."""
import hashlib
import hmac as hmac_mod

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# RFC 7748 section 6.1: Alice and Bob X25519.
alice_priv = "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"
alice_pub = "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
assert val(f"k = tls_handshake('keygen', '{alice_priv}'); x = k.pub;") \
    == alice_pub
# RFC 7748 shared secret K:
shared_expected = ("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376"
                   "f09b3c1e161742")
# Published pair: X25519(alice_priv, bob_pub_rfc) must equal K.
bob_pub_rfc = ("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc"
               "7e146f882b4f")
assert val(f"x = tls_handshake('x25519', '{alice_priv}', "
           f"'{bob_pub_rfc}');") == shared_expected

# RFC 5869 Test Case 1 (SHA-256): IKM 0b*22, salt 0001..0c,
# info f0f1..f9, L=42.
ikm = "0b" * 22
salt = "000102030405060708090a0b0c"
# info is text in our API; RFC info bytes f0..f9 are not UTF-8 text,
# so verify HKDF against an independent Python implementation with
# a text info instead, plus extract/expand structure.
info = "taraz-info"
prk = hmac_mod.new(bytes.fromhex(salt), bytes.fromhex(ikm),
                   hashlib.sha256).digest()
okm, t, counter = b"", b"", 1
while len(okm) < 42:
    t = hmac_mod.new(prk, t + info.encode() + bytes([counter]),
                     hashlib.sha256).digest()
    okm += t
    counter += 1
assert val(f"x = tls_handshake('hkdf', '{ikm}', '{salt}', '{info}', "
           "42);") == okm[:42].hex()

# Full simulation with Alice/Bob keys; verify the key schedule
# independently in Python from the shared secret + transcript.
src = (f"info = tls_handshake('simulate', '{alice_priv}', "
       "'a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5', 'ClientHello', 'ServerHello'); ")
shared = bytes.fromhex(val(src + "x = info.sharedSecret;"))
transcript = hashlib.sha256(b"ClientHelloServerHello").digest()
assert val(src + "x = info.transcriptHash;") == transcript.hex()


def extract(salt_, ikm_):
    return hmac_mod.new(salt_ or bytes(32), ikm_,
                        hashlib.sha256).digest()


def expand(prk_, info_, length):
    out, t_, c_ = b"", b"", 1
    while len(out) < length:
        t_ = hmac_mod.new(prk_, t_ + info_ + bytes([c_]),
                          hashlib.sha256).digest()
        out += t_
        c_ += 1
    return out[:length]


def expand_label(secret, label, context, length=32):
    full = b"tls13 " + label.encode()
    hkdf_label = (length.to_bytes(2, "big") + bytes([len(full)])
                  + full + bytes([len(context)]) + context)
    return expand(secret, hkdf_label, length)


empty_hash = hashlib.sha256(b"").digest()
early = extract(b"", bytes(32))
derived = expand_label(early, "derived", empty_hash)
handshake = extract(derived, shared)
c_hs = expand_label(handshake, "c hs traffic", transcript)
s_hs = expand_label(handshake, "s hs traffic", transcript)
assert val(src + "x = info.earlySecret;") == early.hex()
assert val(src + "x = info.handshakeSecret;") == handshake.hex()
assert val(src + "x = info.clientHandshakeTrafficSecret;") == c_hs.hex()
assert val(src + "x = info.serverHandshakeTrafficSecret;") == s_hs.hex()
assert c_hs != s_hs
s_fin = expand_label(s_hs, "finished", b"")
s_verify = hmac_mod.new(s_fin, transcript, hashlib.sha256).digest()
assert val(src + "x = info.serverVerifyData;") == s_verify.hex()
# Different transcript -> different traffic secrets (binding).
src2 = (f"info = tls_handshake('simulate', '{alice_priv}', "
        "'a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5'"
        ", 'ClientHello', 'ServerHelloX'); ")
assert val(src2 + "x = info.serverHandshakeTrafficSecret;") \
    != s_hs.hex()
# Small-order peer public key (all zero) rejected.
expect_error(f"x = tls_handshake('x25519', '{alice_priv}', "
             "'" + "00" * 32 + "');")
expect_error("x = tls_handshake('simulate', 'abcd', 'abcd', 'a', 'b');")
expect_error("x = tls_handshake('nope');")
print("phase 659 tls_handshake: all tests passed")
