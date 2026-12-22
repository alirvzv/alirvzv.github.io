#!/usr/bin/env python3
"""Phase 660 tests: blockchain. Independent hash recomputation."""
import hashlib

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src):
    return float(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def block_hash(index, ts, data, prev, nonce):
    h = hashlib.sha256()
    h.update(b"taraz-block-v1")
    for part in (str(index).encode(), repr(float(ts)).encode(),
                 data.encode(), prev.encode(), str(nonce).encode()):
        h.update(len(part).to_bytes(4, "big"))
        h.update(part)
    return h.hexdigest()


src = ("chain = blockchain('build', {'genesis', 'tx1', 'tx2'}, 3, "
       "1700000000); ")
assert num(src + "x = chain.length;") == 3
# Genesis: prevHash zero, hash recomputes, proof of work holds.
g_hash = val(src + "x = chain.blocks{1}.hash;")
g_nonce = int(num(src + "x = chain.blocks{1}.nonce;"))
assert val(src + "x = chain.blocks{1}.prevHash;") == "0" * 64
assert g_hash == block_hash(1, 1700000000, "genesis", "0" * 64,
                            g_nonce)
assert g_hash.startswith("000")
# Linkage and timestamps (+600 s per block).
assert val(src + "x = chain.blocks{2}.prevHash;") == g_hash
assert num(src + "x = chain.blocks{2}.timestamp;") == 1700000600
h2 = val(src + "x = chain.blocks{2}.hash;")
n2 = int(num(src + "x = chain.blocks{2}.nonce;"))
assert h2 == block_hash(2, 1700000600, "tx1", g_hash, n2)
assert val(src + "x = chain.tipHash;") == \
    val(src + "x = chain.blocks{3}.hash;")
# Whole-chain verification passes.
info = src + "info = blockchain('verify', chain); "
assert bool(val(info + "x = info.valid;")[0, 0]) is True
assert num(info + "x = info.firstInvalid;") == 0
# Tampering with block 2 data breaks verification at block 2.
tamper = src + "chain.blocks{2}.data = 'forged'; " \
               "info = blockchain('verify', chain); "
assert bool(val(tamper + "x = info.valid;")[0, 0]) is False
assert num(tamper + "x = info.firstInvalid;") == 2
# Re-mining the forged block fixes its own hash but breaks block 3's
# linkage, so the chain still fails (at block 3).
remined = (src + "b = blockchain('mine', 2, 1700000600, 'forged', "
           "chain.blocks{1}.hash, 3); chain.blocks{2} = b; "
           "info = blockchain('verify', chain); ")
assert bool(val(remined + "x = blockchain('verifyblock', b);")[0, 0]) \
    is True
assert num(remined + "x = info.firstInvalid;") == 3
# Deterministic mining: same inputs, same nonce.
b1 = val("b = blockchain('mine', 1, 1700000000, 'genesis', '"
         + "0" * 64 + "', 3); x = b.hash;")
assert b1 == g_hash
# Difficulty 0 mines nonce 0 immediately.
assert num("b = blockchain('mine', 1, 0, 'x', '" + "0" * 64 +
           "', 0); x = b.nonce;") == 0
expect_error("x = blockchain('build', {'a'}, 9, 0);")   # too hard
expect_error("x = blockchain('mine', 1, 0, 'x', 'zz', 1);")
expect_error("x = blockchain('nope');")
print("phase 660 blockchain: all tests passed")
