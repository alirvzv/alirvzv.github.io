#!/usr/bin/env python3
"""Phase 977 tests: updatecheck PEP 440 ordering, hand-checked."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["a"][0, 0].real), env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Stable patch wins; the newer alpha is not an update by default.
avail, info = run("[a, info] = updatecheck('1.61.0', "
                  "{'1.61.1', '1.62.0a1', '1.60.9'});")
assert avail == 1 and info["kind"] == "patch"
assert info["latest"] == "1.62.0a1"
assert info["latestStable"] == "1.61.1"
assert info["target"] == "1.61.1"
assert float(info["nCandidates"][0, 0].real) == 3
# With prerelease allowed the alpha becomes the target.
avail, info = run("[a, info] = updatecheck('1.61.0', "
                  "{'1.61.1', '1.62.0a1'}, 'prerelease');")
assert avail == 1 and info["kind"] == "prerelease"
assert info["target"] == "1.62.0a1"
# Minor and major classification.
avail, info = run("[a, info] = updatecheck('1.61.0', {'1.62.0'});")
assert avail == 1 and info["kind"] == "minor"
avail, info = run("[a, info] = updatecheck('1.61.0', {'2.0.0'});")
assert avail == 1 and info["kind"] == "major"
# No update: equal and older candidates only.
avail, info = run("[a, info] = updatecheck('1.61.0', "
                  "{'1.61.0', '1.60.0'});")
assert avail == 0 and info["kind"] == "none"
assert info["target"] == "1.61.0"
# PEP 440 chain: dev < a < b < rc < final < post.
chain = ["1.0.dev1", "1.0a1", "1.0b2", "1.0rc1", "1.0",
         "1.0.post1"]
for older, newer in zip(chain, chain[1:]):
    avail, info = run(
        f"[a, info] = updatecheck('{older}', {{'{newer}'}}, "
        "'prerelease');")
    assert avail == 1, (older, newer)
    avail, _ = run(
        f"[a, info] = updatecheck('{newer}', {{'{older}'}}, "
        "'prerelease');")
    assert avail == 0, (newer, older)
# Epoch beats any release number.
avail, info = run("[a, info] = updatecheck('9.9.9', {'1!1.0'});")
assert avail == 1 and info["latestStable"] == "1!1.0"
expect_error("[a, info] = updatecheck('latest', {'1.0'});")
expect_error("[a, info] = updatecheck('1.0', {'banana'});")
expect_error("[a, info] = updatecheck('1.0', {'2.0'}, 'beta');")
print("phase 977 updatecheck: all tests passed")
