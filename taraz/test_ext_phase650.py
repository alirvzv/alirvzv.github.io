#!/usr/bin/env python3
"""Phase 650 tests: digitalsign. RFC 8032 + RFC 6979 vectors."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# RFC 8032 TEST 1: seed -> public key, empty-message signature.
seed = "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"
src = f"k = digitalsign('ed25519keygen', '{seed}'); "
assert val(src + "x = k.pub;") == \
    "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
sig = val(src + "x = digitalsign('ed25519sign', '', k.seed);")
assert sig == ("e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e"
               "065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595"
               "bbe24655141438e7a100b")
assert bool(val(src + f"x = digitalsign('ed25519verify', '', "
                f"'{sig}', k.pub);")[0, 0]) is True
# Tampered message / signature must fail.
assert bool(val(src + f"x = digitalsign('ed25519verify', 'x', "
                f"'{sig}', k.pub);")[0, 0]) is False
bad = ("0" if sig[0] != "0" else "1") + sig[1:]
assert bool(val(src + f"x = digitalsign('ed25519verify', '', "
                f"'{bad}', k.pub);")[0, 0]) is False
# Deterministic: same seed + message -> same signature.
s1 = val(src + "x = digitalsign('ed25519sign', 'salam', k.seed);")
s2 = val(src + "x = digitalsign('ed25519sign', 'salam', k.seed);")
assert s1 == s2
assert bool(val(src + f"x = digitalsign('ed25519verify', 'salam', "
                f"'{s1}', k.pub);")[0, 0]) is True

# RFC 6979 A.2.5 P-256 sample: priv C9AF..., msg "sample" ->
# r = EFD48B2A..., s = F7CB1C94...; we normalise to low-s, so the
# returned s must equal n - s_rfc exactly.
priv = "c9afa9d845ba75166b5c215767b1d6934e50c3db36e89b127b8a622b120f6721"
n = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
r_hex = val(f"sig = digitalsign('ecdsasign', 'sample', '{priv}'); "
            "x = sig.r;")
s_hex = val(f"sig = digitalsign('ecdsasign', 'sample', '{priv}'); "
            "x = sig.s;")
assert r_hex == \
    "efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716"
s_rfc = int("f7cb1c942d657c41d436c7a1b6e29f65f3e900dbb9aff4064dc4ab2"
            "f843acda8", 16)
assert int(s_hex, 16) == n - s_rfc and int(s_hex, 16) <= n // 2

# ECDSA round trip with seeded key; wrong message fails.
src2 = "k = digitalsign('ecdsakeygen', 99); sig = digitalsign(" \
       "'ecdsasign', 'salam taraz', k.priv); "
assert bool(val(src2 + "x = digitalsign('ecdsaverify', 'salam taraz', "
                "sig.r, sig.s, k.pubX, k.pubY);")[0, 0]) is True
assert bool(val(src2 + "x = digitalsign('ecdsaverify', 'salam', "
                "sig.r, sig.s, k.pubX, k.pubY);")[0, 0]) is False
# Out-of-range r rejected (false, not error).
assert bool(val(src2 + "x = digitalsign('ecdsaverify', 'salam taraz', "
                "'0', sig.s, k.pubX, k.pubY);")[0, 0]) is False
expect_error("x = digitalsign('ed25519sign', 'm', 'abcd');")
expect_error("x = digitalsign('ecdsasign', 'm', '0');")
expect_error("x = digitalsign('nope');")
print("phase 650 digitalsign: all tests passed")
