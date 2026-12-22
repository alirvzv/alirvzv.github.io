#!/usr/bin/env python3
"""Phase 948 tests: auditchain.  The chain and checkpoint are
recomputed independently here with hashlib/hmac from the spec
in the module docstring; edit/delete/reorder/truncate cases
must localise or be caught by the checkpoint."""
import hashlib
import hmac as hmac_mod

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


ENTRIES = ["login u1", "approve 42", "transfer 900", "logout u1"]
# Independent recomputation.
prev = hashlib.sha256(b"taraz-auditchain-genesis-v1").digest()
expected = []
for entry in ENTRIES:
    data = entry.encode()
    prev = hashlib.sha256(
        prev + len(data).to_bytes(8, "big") + data).digest()
    expected.append(prev.hex())

cell = "{" + ", ".join(f"'{e}'" for e in ENTRIES) + "}"
env = run(f"entries = {cell}; "
          "info = auditchain('build', entries, 'auditor-key');")
info = struct(env, "info")
assert info["hashes"].data[0] == expected
assert info["head"] == expected[-1]
assert float(info["count"][0, 0]) == 4
checkpoint = hmac_mod.new(
    b"auditor-key",
    b"taraz-auditchain-checkpoint-v1" + bytes.fromhex(expected[-1])
    + (4).to_bytes(8, "big"), hashlib.sha256).hexdigest()
assert info["checkpoint"] == checkpoint

SETUP = (f"entries = {cell}; "
         "info = auditchain('build', entries, 'auditor-key'); ")


def verify(entries_cell):
    env = run(SETUP + f"chk = auditchain('verify', "
              f"{entries_cell}, info.hashes);")
    chk = struct(env, "chk")
    return float(chk["ok"][0, 0]), float(chk["firstBad"][0, 0])


assert verify("entries") == (1, 0)
# Edited third entry: first bad is 3.
assert verify("{'login u1', 'approve 42', 'transfer 901', "
              "'logout u1'}") == (0, 3)
# Deleted second entry: chain diverges at 2.
assert verify("{'login u1', 'transfer 900', 'logout u1'}") == (0, 2)
# Reordered entries diverge at the first swap.
assert verify("{'approve 42', 'login u1', 'transfer 900', "
              "'logout u1'}") == (0, 1)
# Appended entry has no recorded hash: bad at 5.
assert verify("{'login u1', 'approve 42', 'transfer 900', "
              "'logout u1', 'login u2'}") == (0, 5)
# Truncation: recorded hashes longer than entries.
assert verify("{'login u1', 'approve 42', 'transfer 900'}") == (0, 4)

# Checkpoint pins head+count: truncated log fails it, full passes.
env = run(SETUP + "ok = auditchain('verifycheckpoint', info.head, "
          "info.count, 'auditor-key', info.checkpoint); "
          "short = auditchain('build', entries(1:3)); "
          "bad = auditchain('verifycheckpoint', short.head, "
          "short.count, 'auditor-key', info.checkpoint); "
          "wrong = auditchain('verifycheckpoint', info.head, "
          "info.count, 'other-key', info.checkpoint); "
          "cp = auditchain('checkpoint', info.head, info.count, "
          "'auditor-key');")
assert bool(env["ok"][0, 0]) is True
assert bool(env["bad"][0, 0]) is False
assert bool(env["wrong"][0, 0]) is False
assert env["cp"] == checkpoint

# Empty log: head is the genesis hash.
env = run("info = auditchain('build', {});")
info = struct(env, "info")
genesis = hashlib.sha256(b"taraz-auditchain-genesis-v1").hexdigest()
assert info["head"] == genesis
assert float(info["count"][0, 0]) == 0
assert info["checkpoint"] == ""

expect_error("info = auditchain('build', [1 2 3]);")
expect_error(SETUP + "chk = auditchain('verify', entries, "
             "{'zz'});")
expect_error("cp = auditchain('checkpoint', 'abcd', 3, 'k');")
expect_error("x = auditchain('bogus');")
print("phase 948 auditchain: all tests passed")
