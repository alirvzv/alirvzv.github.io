#!/usr/bin/env python3
"""Phase 954 tests: smt.  A depth-2 tree is recomputed by
hand here from the spec (defaults, leaf and node hashes);
membership and non-membership proofs verify, wrong values
and stale roots fail, update/delete move the root."""
import hashlib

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


def h(data):
    return hashlib.sha256(data).digest()


# Independent depth-2 recomputation for {'alice':'100'}.
depth = 2
defaults = [h(b"\x02" + b"\x00" * 32)]
for _ in range(depth):
    defaults.append(h(b"\x01" + defaults[-1] + defaults[-1]))
kh = h(b"alice")
path = int.from_bytes(kh, "big") >> (256 - depth)
leaf = h(b"\x00" + kh + h(b"100"))
level = {path: leaf}
for lvl in range(depth):
    parents = {}
    for idx in level:
        parent = idx // 2
        left = level.get(parent * 2, defaults[lvl])
        right = level.get(parent * 2 + 1, defaults[lvl])
        parents[parent] = h(b"\x01" + left + right)
    level = parents
expected_root = level[0].hex()

env = run("info = smt('root', {'alice'}, {'100'}, 2);")
info = struct(env, "info")
assert info["root"] == expected_root
assert float(info["count"][0, 0]) == 1
# Empty tree root is the top default.
env = run("info = smt('root', {}, {}, 2);")
assert struct(env, "info")["root"] == defaults[2].hex()

SETUP = ("keys = {'alice', 'bob', 'carol'}; "
         "values = {'100', '250', '75'}; "
         "info = smt('root', keys, values, 8); ")
# Membership proof verifies; wrong value does not.
env = run(SETUP + "pr = smt('proof', keys, values, 'bob', 8); "
          "ok = smt('verify', 'bob', pr.value, pr.present, "
          "info.root, pr.siblings, 8); "
          "bad = smt('verify', 'bob', '251', 1, info.root, "
          "pr.siblings, 8);")
pr = struct(env, "pr")
assert float(pr["present"][0, 0]) == 1
assert pr["value"] == "250"
assert len(pr["siblings"].data[0]) == 8
assert bool(env["ok"][0, 0]) is True
assert bool(env["bad"][0, 0]) is False
# Non-membership proof for an absent key.
env = run(SETUP + "pr = smt('proof', keys, values, 'dave', 8); "
          "ok = smt('verify', 'dave', pr.value, pr.present, "
          "info.root, pr.siblings, 8); "
          "lie = smt('verify', 'dave', '1', 1, info.root, "
          "pr.siblings, 8);")
pr = struct(env, "pr")
assert float(pr["present"][0, 0]) == 0
assert pr["value"] == ""
assert bool(env["ok"][0, 0]) is True
assert bool(env["lie"][0, 0]) is False

# Update: change bob, insert dave, delete carol; roots move
# and proofs against the new root verify, old root fails.
env = run(SETUP + "up = smt('update', keys, values, 'bob', "
          "'300', 8); "
          "pr = smt('proof', up.keys, up.values, 'bob', 8); "
          "ok = smt('verify', 'bob', '300', 1, up.root, "
          "pr.siblings, 8); "
          "stale = smt('verify', 'bob', '300', 1, info.root, "
          "pr.siblings, 8);")
up = struct(env, "up")
assert up["root"] != struct(env, "info")["root"]
assert up["values"].data[0] == ["100", "300", "75"]
assert bool(env["ok"][0, 0]) is True
assert bool(env["stale"][0, 0]) is False
env = run(SETUP + "up = smt('update', keys, values, 'dave', "
          "'10', 8); "
          "down = smt('update', up.keys, up.values, 'dave', "
          "'', 8);")
assert float(struct(env, "up")["count"][0, 0]) == 4
down = struct(env, "down")
assert float(down["count"][0, 0]) == 3
assert down["root"] == struct(env, "info")["root"]  # round trip
# Order of entries does not change the root.
env = run("a = smt('root', {'alice', 'bob'}, {'100', '250'}, 8); "
          "b = smt('root', {'bob', 'alice'}, {'250', '100'}, 8);")
assert struct(env, "a")["root"] == struct(env, "b")["root"]

expect_error("info = smt('root', {'a', 'a'}, {'1', '2'}, 8);")
expect_error("info = smt('root', {'a'}, {'1', '2'}, 8);")
expect_error("info = smt('root', {'a'}, {''}, 8);")
expect_error("info = smt('root', {'a'}, {'1'}, 0);")
expect_error("info = smt('root', {'a'}, {'1'}, 65);")
expect_error(SETUP + "ok = smt('verify', 'bob', '250', 2, "
             "info.root, {}, 8);")
expect_error("x = smt('bogus');")
print("phase 954 smt: all tests passed")
