#!/usr/bin/env python3
"""Phase 652 tests: merkle. Hand-built RFC 6962 hashes via hashlib."""
import hashlib

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def lh(d):
    return hashlib.sha256(b"\x00" + d).digest()


def nh(a, b):
    return hashlib.sha256(b"\x01" + a + b).digest()


# Four leaves by hand: root = N(N(L(a),L(b)), N(L(c),L(d))).
expected4 = nh(nh(lh(b"a"), lh(b"b")), nh(lh(b"c"), lh(b"d"))).hex()
src = "info = merkle('root', {'a', 'b', 'c', 'd'}); "
assert val(src + "x = info.root;") == expected4
assert float(val(src + "x = info.leafCount;")[0, 0]) == 4
# Three leaves: split k=2 -> root = N(N(L(a),L(b)), L(c)).
expected3 = nh(nh(lh(b"a"), lh(b"b")), lh(b"c")).hex()
assert val("info = merkle('root', {'a', 'b', 'c'}); x = info.root;") \
    == expected3
# One leaf: root is the leaf hash.  Empty: SHA256("").
assert val("info = merkle('root', {'a'}); x = info.root;") == lh(b"a").hex()
assert val("info = merkle('root', {}); x = info.root;") == \
    hashlib.sha256(b"").hexdigest()

# Proofs verify for every index, leaf counts 1..9; tampering fails.
for count in range(1, 10):
    leaves = ", ".join(f"'leaf{i}'" for i in range(count))
    for idx in range(1, count + 1):
        src = (f"leaves = {{{leaves}}}; info = merkle('root', leaves); "
               f"pr = merkle('proof', leaves, {idx}); "
               f"x = merkle('verify', 'leaf{idx - 1}', info.root, "
               "pr.siblings, pr.sides);")
        assert bool(val(src)[0, 0]) is True, (count, idx)
        src_bad = (f"leaves = {{{leaves}}}; info = merkle('root', "
                   f"leaves); pr = merkle('proof', leaves, {idx}); "
                   "x = merkle('verify', 'forged', info.root, "
                   "pr.siblings, pr.sides);")
        assert bool(val(src_bad)[0, 0]) is False, (count, idx)
# Proof length for 8 leaves is log2(8) = 3.
src = ("leaves = {'a','b','c','d','e','f','g','h'}; "
       "pr = merkle('proof', leaves, 5); x = numel(pr.siblings);")
assert float(val(src)[0, 0]) == 3
# Order matters: swapping leaves changes the root.
r1 = val("info = merkle('root', {'a', 'b'}); x = info.root;")
r2 = val("info = merkle('root', {'b', 'a'}); x = info.root;")
assert r1 != r2
expect_error("x = merkle('proof', {'a', 'b'}, 3);")
expect_error("x = merkle('root', [1 2]);")
expect_error("x = merkle('nope', {'a'});")
print("phase 652 merkle: all tests passed")
