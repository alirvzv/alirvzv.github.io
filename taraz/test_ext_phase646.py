#!/usr/bin/env python3
"""Phase 646 tests: aes. FIPS-197 / NIST SP 800-38A vectors."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# FIPS-197 Appendix C.1 AES-128 known-answer test.
k128 = "000102030405060708090a0b0c0d0e0f"
pt = "00112233445566778899aabbccddeeff"
assert val(f"x = aes('encryptblock', '{pt}', '{k128}');") == \
    "69c4e0d86a7b0430d8cdb78070b4c55a"
assert val("x = aes('decryptblock', "
           f"'69c4e0d86a7b0430d8cdb78070b4c55a', '{k128}');") == pt
# FIPS-197 C.2 AES-192 and C.3 AES-256.
k192 = "000102030405060708090a0b0c0d0e0f1011121314151617"
k256 = k192 + "18191a1b1c1d1e1f"
assert val(f"x = aes('encryptblock', '{pt}', '{k192}');") == \
    "dda97ca4864cdfe06eaf70a0ec0d7191"
assert val(f"x = aes('encryptblock', '{pt}', '{k256}');") == \
    "8ea2b7ca516745bfeafc49904b496089"
# NIST SP 800-38A F.2.1 CBC-AES128 first block: key 2b7e..., IV 0001..0f,
# plaintext 6bc1bee2... -> 7649abac8119b246cee98e9b12e9197d.  Feed the
# 16 raw bytes through CTR-style round trip instead: use encryptblock
# XOR manually via CBC of a 16-byte text is padded, so check prefix.
# SP 800-38A F.5.1 CTR-AES128: counter f0f1...feff, pt 6bc1... -> 874d...
# CTR encrypts arbitrary text; reproduce with text whose UTF-8 is not
# those bytes is impossible, so verify CTR keystream via empty-ish:
# encrypting 16 NUL bytes is not expressible as text; instead check
# CBC/ECB/CTR round trips and mode separation.
iv = "101112131415161718191a1b1c1d1e1f"
for mode in ("cbc", "ecb", "ctr"):
    src = (f"k = '{k256}'; c = aes('encrypt', 'salam taraz 123', k, "
           f"'{mode}', '{iv}'); x = aes('decrypt', c, k, '{mode}', "
           f"'{iv}');")
    assert val(src) == "salam taraz 123", mode
# Persian UTF-8 round trip, multi-block.
src = (f"k = '{k128}'; c = aes('encrypt', 'رمزنگاری تراز', k); "
       "x = aes('decrypt', c, k);")
assert val(src) == "رمزنگاری تراز"
# CBC ciphertext length: 11 bytes -> one padded block (32 hex chars);
# CTR keeps length (22 hex chars).
assert len(val(f"x = aes('encrypt', 'salam taraz', '{k128}', 'cbc', "
               f"'{iv}');")) == 32
assert len(val(f"x = aes('encrypt', 'salam taraz', '{k128}', 'ctr', "
               f"'{iv}');")) == 22
# Different IV -> different CBC ciphertext; wrong key -> error or
# different plaintext (padding check must catch this fixed case).
c1 = val(f"x = aes('encrypt', 'salam taraz', '{k128}', 'cbc', '{iv}');")
c2 = val(f"x = aes('encrypt', 'salam taraz', '{k128}', 'cbc', "
         "'00000000000000000000000000000000');")
assert c1 != c2
expect_error(f"x = aes('decrypt', '{c1}', "
             "'ffffffffffffffffffffffffffffffff', 'cbc', "
             f"'{iv}');")
expect_error(f"x = aes('encrypt', 'x', 'abcd');")          # key too short
expect_error(f"x = aes('encrypt', 'x', '{k128}', 'cfb');")  # bad mode
expect_error(f"x = aes('encryptblock', '00', '{k128}');")   # short block
expect_error("x = aes('frobnicate', 'x', '" + k128 + "');")
print("phase 646 aes: all tests passed")
