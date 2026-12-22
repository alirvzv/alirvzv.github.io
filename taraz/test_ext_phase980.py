#!/usr/bin/env python3
"""Phase 980 tests: releasemanifest, Merkle root recomputed."""
import hashlib

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["m"], env["info"].data[0][0]


def merkle(contents):
    level = [hashlib.sha256(c).digest() for c in contents]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(hashlib.sha256(left + right).digest())
        level = nxt
    return level[0].hex()


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Two files, sorted by path: a.txt before b.txt.
manifest, info = run(
    "[m, info] = releasemanifest({'b.txt=world', 'a.txt=hello'});")
lines = manifest.strip().split("\n")
assert lines == [
    f"{hashlib.sha256(b'hello').hexdigest()}  5  a.txt",
    f"{hashlib.sha256(b'world').hexdigest()}  5  b.txt"]
assert info["root"] == merkle([b"hello", b"world"])
assert float(info["nFiles"][0, 0].real) == 2
assert float(info["totalBytes"][0, 0].real) == 10
assert float(info["matches"][0, 0].real) == 0  # no root given
assert [r[0] for r in info["paths"].data] == ["a.txt", "b.txt"]
# Single file: the root is the file digest itself.
manifest, info = run("[m, info] = releasemanifest({'a.txt=hello'});")
assert info["root"] == hashlib.sha256(b"hello").hexdigest()
# Three files: odd leaf duplicated at the first level.
_, info = run("[m, info] = releasemanifest("
              "{'a=1', 'b=2', 'c=3'});")
assert info["root"] == merkle([b"1", b"2", b"3"])
root = info["root"]
# Verification against the expected root.
_, info = run(f"[m, info] = releasemanifest("
              f"{{'a=1', 'b=2', 'c=3'}}, '{root}');")
assert float(info["matches"][0, 0].real) == 1
# Tampered content no longer matches the recorded root.
_, info = run(f"[m, info] = releasemanifest("
              f"{{'a=1', 'b=2', 'c=CHANGED'}}, '{root}');")
assert float(info["matches"][0, 0].real) == 0
assert info["root"] != root
expect_error("[m, info] = releasemanifest({'a=1', 'a=2'});")
expect_error("[m, info] = releasemanifest({'../a=1'});")
expect_error("[m, info] = releasemanifest({'a=1'}, 'short');")
expect_error("[m, info] = releasemanifest({});")
print("phase 980 releasemanifest: all tests passed")
