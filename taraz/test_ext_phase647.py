#!/usr/bin/env python3
"""Phase 647 tests: rsa. Classic textbook vector + OAEP round trip."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Textbook vector (Wikipedia RSA example): p=61, q=53, n=3233,
# e=17, d=2753; m=65 encrypts to 2790 and back.
assert float(val("x = rsa('encryptraw', 65, 17, 3233);")[0, 0]) == 2790
assert float(val("x = rsa('decryptraw', 2790, 2753, 3233);")[0, 0]) == 65
# Same through hex strings: 65=0x41, 17=0x11, 3233=0xca1, 2790=0xae6.
assert val("x = rsa('encryptraw', '41', '11', 'ca1');") == "ae6"

# Seeded key generation is reproducible; verify n = p*q and
# e*d = 1 mod lcm(p-1, q-1) independently in Python.
src = "key = rsa('keygen', 1024, 42); "
n = int(val(src + "x = key.n;"), 16)
p = int(val(src + "x = key.p;"), 16)
q = int(val(src + "x = key.q;"), 16)
e = int(val(src + "x = key.e;"), 16)
d = int(val(src + "x = key.d;"), 16)
assert n == p * q and n.bit_length() == 1024 and e == 65537
import math
assert (e * d) % math.lcm(p - 1, q - 1) == 1
assert val(src + "x = key.n;") == val(src + "x = key.n;")  # seeded

# OAEP round trip (Persian text), ciphertext is exactly k bytes hex.
src2 = (src + "c = rsa('encrypt', 'سلام تراز', key.e, key.n); "
        "x = rsa('decrypt', c, key.d, key.n);")
assert val(src2) == "سلام تراز"
chex = val(src + "x = rsa('encrypt', 'salam', key.e, key.n);")
assert len(chex) == 256  # 1024 bits = 128 bytes = 256 hex chars
# OAEP is randomized: two encryptions of one message differ.
c_a = val(src + "x = rsa('encrypt', 'salam', key.e, key.n);")
c_b = val(src + "x = rsa('encrypt', 'salam', key.e, key.n);")
assert c_a != c_b
# Tampered ciphertext fails OAEP integrity.
bad = ("0" if chex[0] != "0" else "1") + chex[1:]
expect_error(src + f"x = rsa('decrypt', '{bad}', key.d, key.n);")
# OAEP-SHA256 message limit at 1024 bits: k-66 = 62 bytes.
src3 = "key = rsa('keygen', 1024, 7); "
long_msg = "a" * 63  # k=128, limit 62 bytes
expect_error(src3 + f"x = rsa('encrypt', '{long_msg}', key.e, key.n);")
assert val(src3 + "c = rsa('encrypt', '" + "a" * 62 +
           "', key.e, key.n); x = rsa('decrypt', c, key.d, key.n);") \
    == "a" * 62
expect_error("x = rsa('keygen', 128);")        # too small
expect_error("x = rsa('encryptraw', 3233, 17, 3233);")  # m >= n
expect_error("x = rsa('nope');")
print("phase 647 rsa: all tests passed")
