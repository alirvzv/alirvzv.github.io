#!/usr/bin/env python3
"""Phase 935 tests: symexec.  Path counts, feasibility and
witnesses are hand-derived."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["paths"].data[0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Absolute value: two feasible paths, assert proven on both.
paths, info = run(
    "[paths, info] = symexec({'if x > 0', 'y = x', 'else', "
    "'y = -x', 'end', 'assert y >= 0'});")
assert field(info, "nPaths") == 2
assert field(info, "nFeasible") == 2
assert field(info, "nViolations") == 0
assert info["inputs"].data[0] == ["x"]
for p in paths:
    assert float(p["feasible"][0, 0]) == 1
    assert float(p["completed"][0, 0]) == 1
    assert float(p["violated"][0, 0]) == 0
    assert float(p["nAsserts"][0, 0]) == 1
# Witnesses respect their branch: first x > 0, second x <= 0.
assert float(paths[0]["witness"][0, 0]) > 0
assert float(paths[1]["witness"][0, 0]) <= 0

# A real bug: y = 1 above x = 10 breaks assert y == 2, with a
# witness input above 10; the other path is clean.
paths, info = run(
    "[paths, info] = symexec({'if x > 10', 'y = 1', 'else', "
    "'y = 2', 'end', 'assert y == 2'});")
assert field(info, "nViolations") == 1
bad = [p for p in paths if float(p["violated"][0, 0]) == 1]
assert len(bad) == 1
assert float(bad[0]["violationWitness"][0, 0]) > 10

# Infeasible branch is pruned and reported, not executed.
paths, info = run(
    "[paths, info] = symexec({'assume x > 5', 'if x < 0', "
    "'y = 1', 'else', 'y = 2', 'end'});")
assert field(info, "nPaths") == 2
assert field(info, "nFeasible") == 1
assert field(info, "nInfeasible") == 1
pruned = [p for p in paths if float(p["feasible"][0, 0]) == 0]
assert len(pruned) == 1
assert float(pruned[0]["completed"][0, 0]) == 0
assert pruned[0]["witness"].size == 0

# Two equations pin the witness exactly: x = 6, y = 4, and the
# assert x == 6 is proven (its negation is infeasible).
paths, info = run(
    "[paths, info] = symexec({'assume x + y == 10', "
    "'assume x - y == 2', 'assert x == 6'});")
assert field(info, "nPaths") == 1
assert field(info, "nViolations") == 0
wit = [float(v) for v in paths[0]["witness"][0]]
assert abs(wit[0] - 6) < 1e-9 and abs(wit[1] - 4) < 1e-9

# Bounded unrolling: exits after 0, 1, 2, 3 iterations plus one
# truncated path that would enter a fourth time.
paths, info = run(
    "[paths, info] = symexec({'i = 0', 'while i < n', "
    "'i = i + 1', 'end', 'assert i >= 0'}, 'Unroll', 3);")
assert field(info, "nPaths") == 5
assert field(info, "nViolations") == 0
completed = [float(p["completed"][0, 0]) for p in paths]
assert completed.count(1) == 4
assert completed.count(-1) == 1
envs = [p["env"].data[0] for p in paths]
assert ["i = 0"] in envs and ["i = 3"] in envs

# Nonlinear condition: opaque atom, feasibility unknown (-1),
# never guessed.
paths, info = run(
    "[paths, info] = symexec({'if x * x > 4', 'y = 1', "
    "'else', 'y = 0', 'end'});")
assert field(info, "nPaths") == 2
assert field(info, "nUnknown") == 2
assert all(float(p["feasible"][0, 0]) == -1 for p in paths)

# Compound condition: x > 0 && x < 10 forks into the inside
# path and the two outside pieces.
paths, info = run(
    "[paths, info] = symexec({'if x > 0 && x < 10', 'y = 1', "
    "'else', 'y = 0', 'end'});")
assert field(info, "nPaths") == 3
assert field(info, "nFeasible") == 3

expect_error("[paths, info] = symexec({'if x > 0', 'y = 1'});")
expect_error("[paths, info] = symexec({'y = z + 1'}, "
             "'Inputs', {'x'});")
expect_error("[paths, info] = symexec('y = 1');")
expect_error("[paths, info] = symexec({'frobnicate x'});")
print("phase 935 symexec: all tests passed")
