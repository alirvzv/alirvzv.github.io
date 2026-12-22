#!/usr/bin/env python3
"""Phase 931 tests: propcheck.  Shrunk counterexamples are checked
against the hand-known failure boundaries."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bool(env["ok"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# A true property passes every drawn input.
ok, info = run(
    "[ok, info] = propcheck(@(x) x(1)^2 >= 0, -10, 10, "
    "'N', 200, 'Seed', 1);")
assert ok and field(info, "passed") == 1
assert field(info, "nRun") == 200
assert field(info, "failIndex") == 0
assert info["counterexample"].size == 0
assert info["shrunk"].size == 0

# x < 10 on [0, 100]: the boundary point hi = 100 fails at once
# (second case), and shrinking bisects down to the boundary 10.
ok, info = run(
    "[ok, info] = propcheck(@(x) x(1) < 10, 0, 100, "
    "'N', 200, 'Seed', 1);")
assert not ok and field(info, "passed") == 0
assert field(info, "failIndex") == 2
assert float(info["counterexample"][0, 0]) == 100
shrunk = float(info["shrunk"][0, 0])
assert 10 <= shrunk < 10 + 1e-9, shrunk
assert field(info, "shrinkSteps") >= 1

# Two dimensions: x1 + x2 < 10 on [0, 100]^2.  The shrunk point
# still violates, its sum sits on 10, and one coordinate is
# pulled all the way to the simple value 0.
ok, info = run(
    "[ok, info] = propcheck(@(x) x(1) + x(2) < 10, "
    "[0 0], [100 100], 'Seed', 3);")
assert not ok
s = [float(v) for v in info["shrunk"][0]]
assert 10 <= sum(s) < 10 + 1e-9, s
assert min(s) == 0, s
assert field(info, "dim") == 2

# Negative side: x > -5 on [-100, 0] shrinks to just below -5.
ok, info = run(
    "[ok, info] = propcheck(@(x) x(1) > -5, -100, 0, "
    "'Seed', 2);")
assert not ok
shrunk = float(info["shrunk"][0, 0])
assert -5 - 1e-9 < shrunk <= -5, shrunk

# Determinism: the same seed reproduces the same counterexample.
src = ("[ok, info] = propcheck(@(x) x(1) < 0.5, 0, 1, "
       "'N', 50, 'Seed', 7);")
ok1, info1 = run(src)
ok2, info2 = run(src)
assert ok1 == ok2
assert float(info1["counterexample"][0, 0]) == \
    float(info2["counterexample"][0, 0])
assert float(info1["shrunk"][0, 0]) == \
    float(info2["shrunk"][0, 0])

# An error inside the property is a failure of that input:
# x(2) does not exist for a 1-D input, so the first case fails.
ok, info = run(
    "[ok, info] = propcheck(@(x) x(2) > 0, 0, 1, 'N', 10);")
assert not ok and field(info, "failIndex") == 1

# Shrink can be switched off: shrunk is then the raw witness.
ok, info = run(
    "[ok, info] = propcheck(@(x) x(1) < 10, 0, 100, "
    "'Shrink', 0);")
assert not ok
assert float(info["shrunk"][0, 0]) == 100
assert field(info, "shrinkSteps") == 0

expect_error("[ok, info] = propcheck(@(x) true, 10, 0);")
expect_error("[ok, info] = propcheck(@(x) true, [0 0], [1 1 1]);")
expect_error("[ok, info] = propcheck(3, 0, 1);")
expect_error("[ok, info] = propcheck(@(x) x, 0, 1, 'N', 0);")
print("phase 931 propcheck: all tests passed")
