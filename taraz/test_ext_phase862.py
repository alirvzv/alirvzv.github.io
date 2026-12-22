#!/usr/bin/env python3
"""Phase 862 tests: shapleyvalue.  Hand-computed games."""
from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [float(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Glove game: player 1 has the left glove, 2 and 3 right gloves;
# v(S) = 1 iff S holds a pair.  Known Shapley: [2/3, 1/6, 1/6].
phi, info = run(
    "[phi, info] = shapleyvalue([0 0 0 1 0 1 0 1]);", "phi")
vals = row(phi)
assert abs(vals[0] - 2 / 3) < 1e-12
assert abs(vals[1] - 1 / 6) < 1e-12
assert abs(vals[2] - 1 / 6) < 1e-12
assert abs(field(info, "efficiencyGap")) < 1e-12
assert field(info, "totalValue") == 1
# Coalition {1,2} gets 5/6 < v = 1, so phi is outside the core.
assert abs(field(info, "coreMinSlack") - (-1 / 6)) < 1e-12
assert field(info, "inCore") == 0
assert row(info["dummyPlayers"]) == []
# Additive game v(S) = sum of weights [3 5]: phi = weights, in core.
phi, info = run("[phi, info] = shapleyvalue([0 3 5 8]);", "phi")
assert row(phi) == [3, 5]
assert field(info, "inCore") == 1
assert abs(field(info, "coreMinSlack")) < 1e-12
# Player 3 is a dummy: v depends only on {1,2} reaching 10.
# masks: v = 10 iff bits 1 and 2 both set -> indices 4,8 (1-based)
phi, info = run(
    "[phi, info] = shapleyvalue([0 0 0 10 0 0 0 10]);", "phi")
assert row(phi) == [5, 5, 0]
assert row(info["dummyPlayers"]) == [3]
# Symmetric unanimity game n=4: everyone gets 1/4.
v = [0] * 15 + [1]
src = "[phi, info] = shapleyvalue([" + " ".join(map(str, v)) + "]);"
phi, info = run(src, "phi")
assert all(abs(x - 0.25) < 1e-12 for x in row(phi))
expect_error("[phi, info] = shapleyvalue([0 1 2]);")       # not 2^n
expect_error("[phi, info] = shapleyvalue([1 3 5 8]);")     # v(empty)
expect_error("[phi, info] = shapleyvalue([0]);")
print("phase 862 shapleyvalue: all tests passed")
